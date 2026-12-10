"""How a run was made: command, code version, machine and libraries.

Everything here is best effort. A missing git or nvidia-smi leaves a field out,
and nothing here can stop a run from starting.
"""

import os
import platform
import socket
import subprocess
import sys

_TIMEOUT = 5


def _run(args, cwd=None):
    try:
        result = subprocess.run(
            args, cwd=cwd, capture_output=True, text=True, timeout=_TIMEOUT
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def _code_dir():
    """The folder of the script being run, so git describes the training code."""
    script = sys.argv[0] if sys.argv and sys.argv[0] not in ("", "-c") else ""
    folder = os.path.dirname(os.path.abspath(script)) if script else os.getcwd()
    return folder if os.path.isdir(folder) else os.getcwd()


def git_state(save_diff_to):
    """Return the commit and whether there were uncommitted changes.

    Uncommitted changes, staged or not, go to ``save_diff_to`` as a patch, with
    the names of new files that git isn't tracking yet listed at the top.
    """
    cwd = _code_dir()
    commit = _run(["git", "rev-parse", "HEAD"], cwd)
    if commit is None:
        return None
    state = {"commit": commit.strip()}
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd)
    if branch:
        state["branch"] = branch.strip()
    diff = _run(["git", "diff", "HEAD"], cwd) or ""
    untracked = (_run(["git", "ls-files", "--others", "--exclude-standard"], cwd) or "").split()
    state["dirty"] = bool(diff or untracked)
    if state["dirty"]:
        header = "".join(f"# untracked: {name}\n" for name in untracked)
        try:
            with open(save_diff_to, "w") as f:
                f.write(header + diff)
            state["diff"] = os.path.basename(save_diff_to)
        except OSError:
            pass
    return state


def _gpus():
    out = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]
    )
    if not out:
        return None
    return [", ".join(part.strip() for part in line.split(",")) for line in out.strip().splitlines()]


def _packages():
    """Versions of the libraries this program has imported, such as torch and numpy."""
    found = {}
    stdlib = getattr(sys, "stdlib_module_names", ())  # Python 3.10 and later
    for name, module in list(sys.modules.items()):
        if "." in name or name.startswith("_") or module is None or name in stdlib:
            continue
        version = getattr(module, "__version__", None)
        if isinstance(version, str):
            found[name] = version
    torch = sys.modules.get("torch")
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    if isinstance(cuda, str):
        found["torch.cuda"] = cuda
    return dict(sorted(found.items()))


def session(kind, folder, number):
    """Describe this process, for one entry in ``run.json``'s sessions."""
    record = {
        "kind": kind,
        "command": [sys.executable] + sys.argv,
        "cwd": os.getcwd(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    git = git_state(os.path.join(folder, f"git-{number}.diff"))
    if git:
        record["git"] = git
    gpus = _gpus()
    if gpus:
        record["gpus"] = gpus
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        record["cuda_visible_devices"] = visible
    record["packages"] = _packages()
    from .logger import _ram_total_gb  # here, since logger imports this module

    total = _ram_total_gb()
    if total is not None:
        record["ram_total_gb"] = round(total, 3)
    return record
