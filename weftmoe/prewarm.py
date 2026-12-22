"""Compile single-node SM103 training cubins without a GPU or process group."""

import argparse
import os

from . import blackwell_cutlass as bc
from .blackwell_locality import requested


def prepare(args):
    """Prepare checkpoint forward, saved forward and backward for known token counts."""
    h, i, e, k, ep = args.hidden, args.intermediate, args.experts, args.top_k, args.ep
    sms, capacity = args.sms, args.capacity
    affinity = requested()
    device = bc.OFFLINE_SM103
    shared = {"none": 0, "silu": 1, "fused": 3, "te": 5}[args.shared]
    grad_bytes = 4 if args.grad_add else 0
    host = bc.native()
    if args.precision == "fp8":
        from .blackwell_fp8 import TrainingTile, training_tiles, _cluster_kernel

        _, tiles = training_tiles(sms, ep, e, h, i, k, affinity)
        for n in args.tokens:
            tile = tiles.get(n, TrainingTile())
            dynamic = 256 if n * ep * k >= 256 * e else bc.tile_m(ep, e, n, k)
            for back, save in ((False, False), (False, True), (True, False)):
                m = 128 if back else (tile.m if save else 0) or dynamic
                _, bounded, _, ring = host.fp8_ring(ep, e, capacity, k, h, i, sms, affinity, m, 0)
                inference = not (back or save)
                _cluster_kernel(device, sms, h, i, e // ep, k, ep, back, False, affinity, ring, m, save,
                                k=tile.backward_k if back else tile.forward_k if save else 128,
                                depth=tile.backward_stages if back else 0,
                                groups=(bc.combine_groups(n, h) or 1) if inference else 1,
                                bounded=inference and bounded, grad_bytes=grad_bytes if back else 0,
                                shared_mode=0 if back else shared)
        return

    fp4 = args.precision == "nvfp4"
    layout = host.Workspace(ep, e, capacity, k, h, i, sms, fp4, 0, affinity, 0)
    shape = bc.sm103_key(sms, ep, e, h, i, k, args.precision)
    schedule = bc.ForwardSchedule(shape, (layout.active_ring,) * 2, affinity)
    for n in args.tokens:
        m = bc.tile_m(ep, e, n, k)
        for save in (False, True):
            wave = schedule.forward_wave(n, save, shared=bool(shared))
            bc._kernel(device, fp4, layout.capacity, h, i, e, k, ep, layout.ring, layout.sf_ring, sms,
                       m, save, False, min(wave, layout.active_ring // m), affinity,
                       groups=0 if save or shared else bc.combine_groups(n, h),
                       bounded=layout.bounded, active_ring=layout.active_ring, shared_mode=shared)

    def left(width):
        return min(width, (width + 511) // 512 * 256) if fp4 and affinity else width

    bc._backward_kernel(device, fp4, e // ep, h, i, sms, ep, affinity, left(i), left(h), grad_bytes=grad_bytes)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("hidden", "intermediate", "experts", "top-k"):
        p.add_argument("--" + name, required=True, type=int)
    p.add_argument("--ep", type=int, default=8)
    p.add_argument("--sms", type=int, default=148)
    p.add_argument("--tokens", type=int, nargs="+", required=True, help="Rows per rank")
    p.add_argument("--capacity", type=int, help="Runtime max_tokens (default: largest token count)")
    p.add_argument("--precision", choices=("bf16", "nvfp4", "fp8"), default="bf16")
    p.add_argument("--shared", choices=("none", "silu", "fused", "te"))
    p.add_argument("--grad-add", action=argparse.BooleanOptionalAction,
                   default=os.getenv("WEFTMOE_GRAD_ADD", "1") == "1", help="Direct FP32 main_grad writes")
    args = p.parse_args(argv)
    if args.capacity is None:
        args.capacity = max(args.tokens)
    if (min(args.ep, args.experts, args.hidden, args.intermediate, args.sms, *args.tokens) < 1
            or args.sms % 2 or args.experts > 2048 or args.experts // args.ep > 512
            or args.experts % args.ep or not 1 <= args.top_k <= min(32, args.experts)
            or args.capacity < max(args.tokens) or args.hidden % 128 or args.intermediate % 128):
        p.error("Invalid expert shape, EP size or token capacity")
    if args.precision != "fp8":
        if args.hidden % 256 or (args.hidden > 4096 and args.hidden % 512):
            p.error("BF16/NVFP4 requires aligned hidden size")
        try:
            bc.check_routed_width(args.hidden, args.intermediate)
        except ValueError as error:
            p.error(str(error))
    eligible = args.hidden % 256 == 0 and (args.precision != "nvfp4" or args.intermediate % 256 == 0)
    if args.shared is None:
        args.shared = "fused" if eligible and os.getenv("WEFTMOE_SHARED_EXPERT", "1") == "1" else "none"
    if args.shared != "none" and not eligible:
        p.error("This shape requires --shared none")
    prepare(args)
    print(f"Prepared SM103 {args.precision} training cubins in {bc.binary_root()}")


if __name__ == "__main__":
    main()
