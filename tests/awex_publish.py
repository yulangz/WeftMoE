"""Exercise the v1 AWEX writer and a local CUDA IPC reader on real DDP state."""

import hashlib
import subprocess
import sys
from types import SimpleNamespace

import torch


def digest(weights):
    checksum = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        checksum.update(name.encode())
        checksum.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy())
    return checksum.hexdigest()


def check_publish(ddp, optimizer, adapter, version):
    from areal.engine.awex.adapters.megatron_adapter import AwexMegatronAdapter
    from areal.engine.megatron_utils.weight_residency import MegatronWeightResidency

    # Stand in for the metadata server and HF name conversion only. Read the
    # writer's actual serialized groups from a different process on this GPU.
    rank = torch.distributed.get_rank()
    device = torch.cuda.current_device()
    engine = SimpleNamespace(model=[ddp], optimizer=optimizer, _weftmoe_adapter=adapter)
    writer = object.__new__(AwexMegatronAdapter)
    writer._engine = engine
    writer._residency = MegatronWeightResidency(engine)
    writer._legacy_ip_address = "local"
    writer._legacy_physical_gpu_id = device
    writer._legacy_logical_train_rank = rank
    writer._legacy_timeout_s = 90
    writer._rank_info = {}
    writer._pending_ipc_export = None
    writer._lazy_initialize_legacy_colocate = lambda: None
    manager = adapter._local_masters
    params = {name: p for name, p in ddp.named_parameters() if id(p) in manager.masters}
    assert params and all(p.untyped_storage().nbytes() == 0 for p in params.values())
    expected = digest({name: manager.masters[id(p)].view(p.shape).bfloat16() for name, p in params.items()})
    calls = []

    def convert():
        calls.append("convert")
        assert writer._residency.is_released("optimizer")
        assert all(p.untyped_storage().nbytes() > 0 for p in params.values())
        return {name: p.detach().view(p.shape) for name, p in params.items()}

    def put(key, value):
        if key.startswith("training_serialized_weights"):
            calls.append("publish")
            assert writer._pending_ipc_export is not None
            assert all(p.untyped_storage().nbytes() == 0 for p in params.values())
            subprocess.run([sys.executable, __file__, str(device), expected],
                           input=value[2], timeout=90, check=True)

    def ack(key, timeout):
        calls.append("ack")
        assert writer._pending_ipc_export is not None
        return {"ok": True}

    writer.get_local_shard_parameters = convert
    writer._legacy_meta_server_client = SimpleNamespace(
        put_object=put, get_object=ack, add_object_to_set=lambda *_: None,
        delete_if_exists=lambda *_: None,
    )
    writer.execute_legacy_colocate_weight_update(version)
    assert calls == ["convert", "publish", "ack"] and writer._pending_ipc_export is None
    writer.resume_memory()
    writer.ensure_grad_buffers()
    print(rank, "AWEX_FIRST_PUBLISH_PASS", version, len(params), flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(sys.argv[1]))
    from awex.util.tensor_util import reconstruct_ipc_weights

    received, groups = reconstruct_ipc_weights(sys.stdin.buffer.read())
    assert groups and digest(received) == sys.argv[2]
