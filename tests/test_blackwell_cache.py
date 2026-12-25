"""CPU-only cache publication, recovery and exact schedule selection."""

import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from weftmoe import _blackwell_cache as cache


def test_default_private_directory_and_explicit_root(tmp_path, monkeypatch):
    monkeypatch.setattr(cache.tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv("WEFTMOE_ROOT", raising=False)
    root = cache.binary_root()
    assert root.parent.parent == tmp_path and root.parent.stat().st_mode & 0o077 == 0
    root.parent.chmod(0o755)
    with pytest.raises(RuntimeError, match="private"):
        cache.binary_root()
    monkeypatch.setenv("WEFTMOE_ROOT", str(tmp_path / "override"))
    assert cache.binary_root() == tmp_path / "override/blackwell"


@pytest.mark.parametrize("suffix,module", [(".so", "worker_v1"), (".cubin", None)])
@pytest.mark.parametrize("mask", [0o022, 0o027, 0o077])
def test_read_only_hit_respects_publisher_umask(tmp_path, monkeypatch, suffix, module, mask):
    target = tmp_path / ("worker" + suffix)

    def build(work):
        path = work / "out"
        path.write_bytes(b"complete")
        return path, module

    previous = os.umask(mask)
    try:
        assert cache.artifact(target, build) == module
    finally:
        os.umask(previous)
    for path in (target, target.with_suffix(".json")):
        assert path.stat().st_mode & 0o777 == 0o666 & ~mask
    # Simulate a prewarmed image without a writable directory, even as root.
    lock = target.with_suffix(".lock")
    lock.unlink()
    monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: pytest.fail("mkdir on hit"))
    monkeypatch.setattr(cache, "_acquire", lambda *a: pytest.fail("lock on hit"))
    assert cache.artifact(target, lambda _: pytest.fail("built on hit")) == module
    assert not lock.exists()


def test_recheck_artifact_after_concurrent_replace(tmp_path, monkeypatch):
    target = tmp_path / "worker.cubin"
    source = tmp_path / "image"
    source.write_bytes(b"complete")
    cache.artifact(target, lambda _: (source, None))
    reads = Mock(side_effect=[OSError(errno.ESTALE, "stale"), source.read_bytes()])
    locks = Mock(wraps=cache._acquire)
    monkeypatch.setattr(Path, "read_bytes", reads)
    monkeypatch.setattr(cache, "_acquire", locks)
    cache.artifact(target, lambda _: pytest.fail("missed concurrent publish"))
    assert reads.call_count == 2 and locks.call_count == 1


def test_failed_builder_and_corruption(tmp_path):
    target = tmp_path / "kernel.cubin"

    def fail(work):
        (work / "kernel").write_bytes(b"partial")
        raise RuntimeError("nvcc failed")

    def build(work):
        path = work / "kernel"
        path.write_bytes(b"complete")
        return path, None

    with pytest.raises(RuntimeError, match="nvcc"):
        cache.artifact(target, fail)
    assert not target.exists() and not target.with_suffix(".json").exists()
    cache.artifact(target, build)
    for bad in (target, target.with_suffix(".json")):
        bad.write_bytes(b"xxxxxxxx")
        cache.artifact(target, build)
        assert target.read_bytes() == b"complete"
        cache.artifact(target, fail)  # A cache hit must never invoke the compiler.


def test_process_death_and_concurrent_retry(tmp_path):
    target = tmp_path / "worker.cubin"
    script = """
import os, signal, sys, time
from pathlib import Path
from weftmoe._blackwell_cache import artifact

target = Path(sys.argv[1])
def build(work):
    (work / 'lock').touch(exist_ok=False)
    if sys.argv[2] == 'die':
        os.kill(os.getpid(), signal.SIGKILL)
    with (target.parent / 'attempts').open('a') as out:
        out.write('x')
    path = work / 'out'
    path.write_bytes(b'partial')
    time.sleep(.1)
    path.write_bytes(b'published')
    return path, None
artifact(target, build)
assert target.read_bytes() == b'published'
"""
    env = dict(os.environ, TMPDIR=str(tmp_path))
    cmd = [sys.executable, "-c", script, str(target)]
    assert subprocess.run([*cmd, "die"], env=env, timeout=20).returncode == -9
    assert not target.exists()
    workers = [subprocess.Popen([*cmd, "retry"], env=env) for _ in range(4)]
    try:
        assert all(worker.wait(timeout=20) == 0 for worker in workers)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    assert (tmp_path / "attempts").read_text() == "x"


@pytest.fixture
def backend(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from weftmoe import blackwell_cutlass as bc

    monkeypatch.setenv("WEFTMOE_ROOT", str(tmp_path))
    for key in ("WEFTMOE_SM103_FORWARD_PROFILE", "WEFTMOE_SM103_FORWARD_WAVE_BLOCKS",
                "WEFTMOE_SM103_FP8_PROFILE", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        monkeypatch.delenv(key, raising=False)
    return bc


def test_cubin_identity_and_legacy_hit(backend, monkeypatch, tmp_path):
    bc = backend
    builds = []

    def compile_one(cmd, check):
        assert check
        builds.append(cmd)
        Path(cmd[-1]).write_bytes(b"compiled")

    monkeypatch.setattr(bc.subprocess, "run", compile_one)
    monkeypatch.setattr(bc, "_toolchain", lambda: (tmp_path, tmp_path, tmp_path, "version"))
    monkeypatch.setattr(bc.torch.cuda, "get_device_capability", lambda device: (10, device))
    monkeypatch.setattr(bc, "native", lambda: SimpleNamespace(Kernel=lambda p, *a: Path(p).read_bytes()))
    legacy = tmp_path / "blackwell/version/103a" / (hashlib.sha256(b"source").hexdigest() + ".cubin")
    legacy.parent.mkdir(parents=True)
    legacy.write_bytes(b"existing")
    assert bc._compile("source", 3, 0, 148) == b"existing"
    legacy.unlink()
    assert bc._compile("source", 3, 0, 148) == b"existing"
    assert not builds
    assert bc._compile("source", 0, 0, 148) == b"compiled"
    path = bc._compile("other", bc.OFFLINE_SM103, 0, 148)
    assert path.read_bytes() == bc._compile("other", 3, 0, 148)
    assert len(builds) == 2
    monkeypatch.setenv("NVCC_APPEND_FLAGS", "-lineinfo")
    bc._compile("other", 3, 0, 148)
    assert len(builds) == 3


def test_forward_defaults_and_tune_publication(backend, tmp_path, monkeypatch):
    from tools.autotune_common import publish_profile

    bc = backend
    shape = bc.sm103_key(148, 8, 256, 2048, 512, 8, "bf16")

    def plan(key=shape, ring=693120, affinity=False, automatic=True):
        return bc.ForwardSchedule(key, (ring, ring), affinity, automatic=automatic)

    first = plan()
    assert first.forward_wave(8192, True) == 16
    assert first.forward_wave(8193, True) == first.forward_wave(8192, False) == 0
    assert first.forward_wave(8192, True, shared=True) == 0
    for other in (plan(ring=627840), plan(key=shape.replace("ep8", "ep4")),
                  plan(affinity=True), plan(automatic=False)):
        assert other.forward_wave(8192, True) == 0

    key = first.forward_profile_key(True)
    publish_profile(bc.forward_profile_path(), key, {8192: 32})
    assert first.forward_wave(8192, True) == 16  # An active graph keeps its original selection.
    publish_profile(bc.forward_profile_path(), first.forward_profile_key(False), {8192: 8})
    assert plan().forward_wave(8192, False, active_ring=693120) == 8
    assert plan().forward_wave(8192, False, active_ring=627840) == 0
    assert plan().forward_wave(8192, True) == 32
    assert plan().forward_wave(20480, True) == 16
    monkeypatch.setenv("WEFTMOE_SM103_FORWARD_PROFILE", str(tmp_path / "custom.json"))
    assert plan().forward_wave(8192, True) == 0
    publish_profile(bc.forward_profile_path(), key, {8192: 8})
    assert plan().forward_wave(8192, True) == 8
    assert plan().forward_wave(20480, True) == 0
    monkeypatch.setenv("WEFTMOE_SM103_FORWARD_WAVE_BLOCKS", "0")
    assert plan().forward_wave(8192, True) == 0
    monkeypatch.setenv("WEFTMOE_SM103_FORWARD_WAVE_BLOCKS", "-1")
    with pytest.raises(ValueError, match="nonnegative"):
        plan()


def test_fp8_exact_profile_key(backend, monkeypatch):
    pytest.importorskip("triton")
    from weftmoe import blackwell_fp8 as fp

    monkeypatch.setattr(backend, "_toolchain", lambda: (None, None, None, "build"))
    args = (148, 8, 256, 2048, 512, 8)
    key, tiles = fp.training_tiles(*args, False)
    assert tiles == {}
    path = fp.training_profile_path()
    path.write_text(json.dumps({key: {"512": {"m": 128}}}))
    assert fp.training_tiles(*args, False)[1] == {512: fp.TrainingTile(m=128)}
    assert not fp.training_tiles(*args, True)[1]
    path.write_text(json.dumps({key: {"512": {"m": 7}}}))
    with pytest.raises(ValueError, match="Invalid"):
        fp.training_tiles(*args, False)


def test_profile_reopens_stale_handles(tmp_path, monkeypatch):
    path = tmp_path / "profile.json"
    path.with_suffix(".json.lock").touch()
    reader = Mock()
    monkeypatch.setattr(Path, "read_text", reader)
    locks = Mock(wraps=cache._acquire)
    monkeypatch.setattr(cache, "_acquire", locks)
    reader.side_effect = [OSError(errno.ESTALE, "stale"), '{"k": 1}']
    assert cache.read_profile(path) == {"k": 1}
    reader.side_effect = OSError(errno.ESTALE, "persistent")
    with pytest.raises(OSError, match="persistent"):
        cache.read_profile(path)
    assert reader.call_count == 5
    assert [call.args[1] for call in locks.call_args_list] == [cache.fcntl.LOCK_SH] * 3


def test_busy_lock_has_a_deadline(monkeypatch, tmp_path):
    def busy(*args):
        raise BlockingIOError

    monkeypatch.setattr(cache.fcntl, "flock", busy)
    monkeypatch.setattr(cache, "time", SimpleNamespace(monotonic=iter([0, 901]).__next__))
    with pytest.raises(TimeoutError, match="worker.lock"):
        cache.artifact(tmp_path / "worker.cubin", pytest.fail)


def test_launcher_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, TMPDIR=str(tmp_path), WEFTMOE_ROOT=str(tmp_path / "shared"))
    env.pop("PYTHONPATH", None)
    env.pop("TRITON_CACHE_DIR", None)
    cmd = [sys.executable, str(root / "tools/with_weftmoe.py"), sys.executable, "-c",
           "import os, weftmoe; print(weftmoe.__file__); print(os.environ['TRITON_CACHE_DIR'])"]
    path, triton = subprocess.check_output(cmd, cwd=tmp_path, env=env, text=True).splitlines()
    assert Path(path).resolve() == root / "weftmoe/__init__.py"
    assert Path(triton) == tmp_path / f"weftmoe-{os.getuid()}/triton"
    assert not (tmp_path / "shared").exists()
    env["TRITON_CACHE_DIR"] = str(tmp_path / "explicit")
    assert subprocess.check_output(cmd, cwd=tmp_path, env=env, text=True).splitlines()[1] == env["TRITON_CACHE_DIR"]


def test_offline_prewarm_uses_matched_schedule(backend, monkeypatch, tmp_path):
    pytest.importorskip("triton")
    from weftmoe import prewarm

    bc = backend
    monkeypatch.setenv("WEFTMOE_SM103_DIE_AFFINITY", "0")
    layout = SimpleNamespace(active_ring=693120, ring=693120, sf_ring=0, capacity=21120, bounded=False)
    monkeypatch.setattr(bc, "native", lambda: SimpleNamespace(Workspace=lambda *args: layout))
    monkeypatch.setattr(bc.torch.distributed, "init_process_group", lambda *a: pytest.fail("initialized PG"))
    monkeypatch.setattr(bc.torch.cuda, "get_device_capability", lambda *a: pytest.fail("queried a GPU"))
    calls = []
    monkeypatch.setattr(bc, "_kernel", lambda *a, **kw: calls.append((a[0], a[12], a[13], a[14])))
    monkeypatch.setattr(bc, "_backward_kernel", lambda *a, **kw: calls.append((a[0], kw["grad_bytes"])))
    args = "--hidden 2048 --intermediate 512 --experts 256 --top-k 8 --tokens 8192 --capacity 21120".split()
    prewarm.main([*args, "--precision", "nvfp4", "--shared", "none", "--grad-add"])
    assert calls == [
        (bc.OFFLINE_SM103, False, True, 0),
        (bc.OFFLINE_SM103, True, True, 16),
        (bc.OFFLINE_SM103, 4),
    ]
    with pytest.raises(SystemExit):
        prewarm.main([*args, "--intermediate", "16512"])
