"""Run a command against this checkout, keeping Triton builds node-local by default."""

import os
from pathlib import Path
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python tools/with_weftmoe.py COMMAND [ARG ...]")
    root = str(Path(__file__).resolve().parents[1])
    sys.path.insert(0, root)
    from weftmoe._blackwell_cache import local_root

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    if not env.get("TRITON_CACHE_DIR"):
        env["TRITON_CACHE_DIR"] = str(local_root() / "triton")
    os.execvpe(sys.argv[1], sys.argv[1:], env)


if __name__ == "__main__":
    main()
