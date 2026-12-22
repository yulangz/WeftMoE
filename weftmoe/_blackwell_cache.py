"""Publish Blackwell binaries only after a successful, private build."""

from contextlib import nullcontext
import errno
import fcntl
from functools import cache
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import sysconfig
import tempfile
import time

from .tuning import cache_root, digest


def report(message, *args):
    if os.environ.get("RANK", "0") == "0":
        level = logging.WARNING if os.environ.get("WEFTMOE_CACHE_LOG") == "1" else logging.INFO
        logging.getLogger(__name__).log(level, "WeftMoE " + message, *args)


def read_profile(path):
    # A CPFS client can invalidate an open handle during atomic replacement.
    # On ESTALE, coordinate with publish_profile through its existing inode.
    # Ordinary reads (including read-only packaged tables) need no lock file.
    for attempt in range(3):
        guard = nullcontext()
        if attempt:
            try:
                guard = path.with_suffix(path.suffix + ".lock").open("r")
            except FileNotFoundError:
                pass
        with guard as lock:
            if lock is not None:
                _acquire(lock, fcntl.LOCK_SH)
            try:
                return json.loads(path.read_text())
            except FileNotFoundError:
                return {}
            except OSError as error:
                if error.errno != errno.ESTALE or attempt == 2:
                    raise


def local_root():
    root = Path(tempfile.gettempdir()) / f"weftmoe-{os.getuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if root.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f"Expected a private WeftMoE cache at {root}. Set WEFTMOE_ROOT explicitly.")
    return root


def binary_root():
    root = cache_root() if os.environ.get("WEFTMOE_ROOT") else local_root()
    return root / "blackwell"


def _publish(target, data):
    # Create beside the destination with the writer's umask and directory ACL.
    temporary = target.parent / f".weft-{secrets.token_hex(16)}.tmp"
    stream = temporary.open("xb")
    try:
        with stream:
            stream.write(data)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def _acquire(lock, operation=fcntl.LOCK_EX):
    deadline = time.monotonic() + 900
    while True:
        try:
            fcntl.flock(lock, operation | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {lock.name}. Check the builder or use a local WEFTMOE_ROOT.")
            time.sleep(.1)


def _verified(target):
    try:
        record = json.loads(target.with_suffix(".json").read_text())
        module = record["module"]
        valid = (isinstance(module, str) and module.startswith(target.stem)
                 if target.suffix == ".so" else module is None)
        if (valid and record["key"] == target.name and record["size"] == target.stat().st_size > 0
                and record["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()):
            report("cache hit %s", target)
            return record
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    return None


def artifact(target, build):
    """Read verified hits without writes. Serialize builders per key on misses."""
    try:
        if (record := _verified(target)) is not None:
            return record["module"]
    except OSError as error:
        # A concurrent rename on a shared mount can invalidate an open handle.
        if error.errno != errno.ESTALE:
            raise
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_suffix(".lock").open("a") as lock:
        _acquire(lock)
        # Another builder may have published between our two reads.
        if (record := _verified(target)) is not None:
            return record["module"]
        report("building %s", target)
        # A killed process can strand a PyTorch FileBaton in this directory.
        # A subsequent attempt gets a new directory and never waits on it.
        with tempfile.TemporaryDirectory(prefix="weftmoe-build-") as tmp:
            path, module = build(Path(tmp))
            data = path.read_bytes()
            if not data:
                raise RuntimeError(f"Empty WeftMoE build output for {target}")
            record = dict(key=target.name, size=len(data), sha256=hashlib.sha256(data).hexdigest(), module=module)
            _publish(target, data)
            _publish(target.with_suffix(".json"), json.dumps(record).encode())
            return module


@cache
def _abi():
    import torch

    cxx = shutil.which(os.environ.get("CXX", "c++"))
    compiler = None
    if cxx:
        info = os.stat(cxx)
        compiler = (os.path.realpath(cxx), info.st_size, info.st_mtime_ns)
    return (sysconfig.get_config_var("SOABI"), torch.__version__, torch.version.cuda, torch.version.git_version,
            torch._C._GLIBCXX_USE_CXX11_ABI, getattr(torch._C, "_PYBIND11_BUILD_ABI", None), compiler)


def load_extension(*, name, sources, **options):
    """Build with torch in an isolated directory, then import the published module."""
    from torch.utils.cpp_extension import load

    from .jit import source_root

    # Callers hash the header trees. Relocating identical bundled sources
    # between a checkout and a wheel does not invalidate the extension.
    root = source_root()
    includes = [str(p.relative_to(root) if p.is_relative_to(root) else p)
                for p in map(Path, options.get("extra_include_paths", ()))]
    key = digest(dict(name=name, abi=_abi(), options=dict(options, extra_include_paths=includes),
                      sources=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources],
                      env={k: os.getenv(k) for k in ("CC", "CXX", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "PYTORCH_NVCC",
                                                     "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")}))
    name = f"{name}_{key[:24]}"
    target = binary_root() / "extensions" / (name + ".so")
    built = None

    def build(directory):
        nonlocal built
        built = load(name=name, sources=sources, build_directory=str(directory), **options)
        # PyTorch may append a version suffix after a failed in-process build.
        return Path(built.__file__), built.__name__

    module_name = artifact(target, build)
    if built is not None:
        built.__file__ = str(target)
        if built.__spec__ is not None:
            built.__spec__.origin = str(target)
        return built
    spec = importlib.util.spec_from_file_location(module_name, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
