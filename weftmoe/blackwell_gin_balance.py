"""Node-local placement using the same symmetric arena as GIN training."""

import torch
from torch.distributed import _symmetric_memory as symm

from .blackwell_gin import extension


def remap_(ids, placement):
    """Change only the physical owner after sorting the wire IDs."""
    assert ids.is_contiguous() and ids.dtype == torch.int64
    extension().gin_remap(ids.data_ptr(), ids.numel(), placement.data_ptr(), len(placement),
                          torch.cuda.current_stream().cuda_stream)


class LocalExchange:
    """Use local sources as a routing hint. A wrong hint can cost time but cannot drop an expert."""

    def __init__(self, rt):
        self.part = rt.native
        self.swaps = 4
        self.device = rt.stream.device
        self.group = self.part.local_group
        self.rank, self.lanes = self.group.rank(), self.group.size()
        self.unit = rt.hidden * rt.intermediate
        self.local = rt.experts // rt.world
        self.count = self.lanes * self.local
        self.start = self.part.node * self.count
        self.nv_scales = (rt.nvfp4_scales.w1, rt.nvfp4_scales.w2)
        self.nv_spare = None
        # NVFP4 W and WT with both scales take 2 * (1/2 + 1/16) bytes per
        # parameter. Reuse the larger BF16 dW mailbox between phases.
        self.words = 3 * self.unit * self.swaps
        size = self.words + 2 * self.count
        first = self.part
        # Publication finishes before launch. Neither the ignored output
        # nor the dY buffer belongs to a saved tape.
        first.dummy = first.dy_buffer[:len(first.dummy)]
        if first.dy_buffer.numel() >= size:
            # The mailbox + histogram occupy the start of the same symmetric
            # allocation. The install completes before dummy is written. dY
            # is staged anew in backward and all remote reads finish before
            # the first dW exchange barrier. Keep the original peer bases.
            self.arena = first.dy_buffer.view(-1)[:size]
            self.handle, self.peers = first.dy_handle, first.dy_peers
        else:
            self.arena = symm.empty(size, dtype=torch.bfloat16, device=self.device)
            self.handle = symm.rendezvous(self.arena, group=self.group)
            self.peers = torch.tensor(self.handle.buffer_ptrs, device=self.device, dtype=torch.int64)
        self.last_moves = None
        self.publish_stream = torch.cuda.Stream(device=self.device)
        self.fence = (torch.zeros(1, device=self.device, dtype=torch.int32)
                      if symm.get_backend("cuda") == "NCCL" else None)

    def barrier(self):
        if self.fence is not None:
            torch.distributed.all_reduce(self.fence, group=self.group, async_op=True).wait()
        else:
            self.handle.barrier(channel=0, timeout_ms=120000)

    def plan(self, routes):
        hist = self.arena[self.words:].view(torch.int32)
        hist.zero_()
        stream = torch.cuda.current_stream().cuda_stream
        if routes.numel():
            extension().gin_histogram(routes.data_ptr(), hist.data_ptr(), routes.numel(),
                                      self.start, self.count, stream)
        self.barrier()
        placement = torch.empty_like(hist)
        moved = hist.new_empty(self.swaps * self.lanes)
        extension().gin_plan(self.peers.data_ptr(), self.words // 2, self.local,
                             placement.data_ptr(), moved.data_ptr(), stream)
        self.last_moves = moved
        return placement, moved

    def _exchange(self, plan, source, image=None):
        # Only swapped slots travel over NVLink. Install populates a packed
        # image for every slot. Restoring dW writes only the moved slots.
        placement, moved = plan
        panels = []
        for i, src in enumerate(source):
            if not src.is_contiguous() or src.nbytes % (16 * self.local):
                raise ValueError("Expected aligned, contiguous expert panels")
            panels.append((src.data_ptr(), image[i].data_ptr() if image else 0, src.nbytes // (16 * self.local)))
        args = (tuple(panels), self.peers.data_ptr(), placement.data_ptr(), moved.data_ptr(),
                self.rank, self.local, self.words // (8 * self.swaps))
        stream = torch.cuda.current_stream().cuda_stream
        for push in (True, False):
            self.barrier()
            extension().gin_copy(*args, push, stream)

    def exchange_gradients(self, plan, dw1, dw2):
        assert dw1.dtype == dw2.dtype == torch.bfloat16
        self._exchange(plan, (dw1, dw2))

    def _publish_nvfp4(self, plan, weights, retain_backward_state):
        from .nvfp4 import _training_storage

        if tuple(w.scale for w in weights) != self.nv_scales:
            raise ValueError("Prepared NVFP4 training scales differ from the runtime")
        # Keep one spare allocation across steps. A live tape owns its image
        # until backward, so concurrent forwards get distinct storage.
        image, self.nv_spare = self.nv_spare, None
        if image is None:
            image = tuple(_training_storage(w, w.scale, True) for w in weights)
        src = tuple(t for w in weights for t in w.local_panels(retain_backward_state))
        dst = tuple(t for w in image for t in w.local_panels(retain_backward_state))
        if len(src) != len(dst) or any(
            a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
            or not a.is_contiguous() or a.data_ptr() % 16
            for a, b in zip(src, dst)
        ):
            raise ValueError("Expected die-local packed NVFP4 training weights and block scales")
        self._exchange(plan, src, dst)
        return image

    @torch.no_grad()
    def publish(self, routes, weights, retain_backward_state=True):
        plan = self.plan(routes)
        return plan, self._publish_nvfp4(plan, weights, retain_backward_state)

    def forward(self, routes, weights, call, *, retain_backward_state=True):
        # The ID histogram and local exchanges use only the local routes
        # and weights. Dispatch the original packet before waiting on them.
        stream = self.publish_stream
        caller = torch.cuda.current_stream(self.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                plan, image = self.publish(routes, weights, retain_backward_state)
                ready = stream.record_event()
            for tensor in (*plan, *image):
                tensor.record_stream(caller)
            self.part.worker_map = plan[0]
            self.part.worker_ready = ready
            tape = call(image)
        finally:
            # Inputs may be released as soon as the caller resumes.
            caller.wait_stream(stream)
            self.part.worker_map = self.part.worker_ready = None
        if tape.state is not None:
            tape.local_swap = plan
            tape.nv_image = image
        else:
            self.nv_spare = image
        return tape

    def finish(self, tape, result):
        plan = getattr(tape, 'local_swap', None)
        if plan is not None:
            self.exchange_gradients(plan, *result[2:4])
            tape.local_swap = None
            self.nv_spare, tape.nv_image = tape.nv_image, None
        return result
