"""The ALAG logger.

``log()`` runs inside the training loop, so it does no I/O, no formatting and
takes no lock. It puts raw values on a deque and returns. A daemon thread does
the formatting and the disk writes.

Three threads may run beside the training loop:

- the writer, which turns queued values into lines in the run's files;
- the status thread, which rewrites ``status.json`` every few seconds, so a
  killed process shows up as a heartbeat that stopped;
- the system thread, if ``system_metrics=True``.
"""

import atexit
import collections
import csv
import dataclasses
import glob
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
import warnings
import weakref
import zlib
from typing import Optional

from . import _console, _notify, _record

_FLUSH_INTERVAL = 1.0  # seconds between background writes
_STATUS_INTERVAL = 5.0  # seconds between heartbeats in status.json
_SYSTEM_INTERVAL = 10.0  # seconds between system metric samples
_RATE_WINDOW = 300.0  # seconds of history used for the speed and ETA
_GPU_FIELDS = (
    ("utilization.gpu", "util_percent"),
    ("memory.used", "memory_gb"),
    ("temperature.gpu", "temperature_c"),
    ("power.draw", "power_w"),
)
_GOALS = ("min", "max")

_live = weakref.WeakSet()  # loggers that are open, told about uncaught exceptions
_hook_lock = threading.Lock()
_hook_installed = False


def _check_segment(kind, value):
    if not value or value in (".", "..") or "/" in value or "\\" in value:
        raise ValueError(f"invalid {kind} name: {value!r}")


def _check_image_name(name):
    parts = name.split("/")
    if "\\" in name or any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"invalid image name: {name!r}")


def _write_json(path, data):
    """Write a small JSON file atomically, so the viewer never reads half of it."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)


def _update_json(path, default, change):
    """Read, change and rewrite a small JSON file.

    A file that isn't valid JSON is kept as ``<name>.corrupt-<time>`` instead of
    being replaced, so a hand edit with a typo isn't lost.
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        data = default
    except ValueError:
        kept = f"{path}.corrupt-{int(time.time())}"
        try:
            os.replace(path, kept)
            warnings.warn(f"alag: {path} wasn't valid JSON; kept it as {kept}", stacklevel=3)
        except OSError:
            pass
        data = default
    if type(data) is not type(default):
        data = default
    _write_json(path, change(data))


def _parse_gpus(text):
    """Turn nvidia-smi CSV output into metrics, skipping fields shown as [N/A]."""
    stats = {}
    for index, line in enumerate(text.strip().splitlines()):
        for (_, name), value in zip(_GPU_FIELDS, line.split(",")):
            try:
                number = float(value)
            except ValueError:
                continue
            stats[f"system/gpu{index}_{name}"] = (
                number / 1024 if name == "memory_gb" else number
            )
    return stats


def _read_gpus():
    """Return GPU metrics: None if nvidia-smi isn't installed, {} if this call failed.

    A failed call is often the moment the numbers matter, after a GPU fault for
    example, so only a missing nvidia-smi stops the sampling for good.
    """
    query = ",".join(field for field, _ in _GPU_FIELDS)
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError:
        return None
    except (OSError, subprocess.SubprocessError):
        return {}
    return _parse_gpus(result.stdout) if result.returncode == 0 else {}


def _new_experiment_dir(parent, experiment):
    """Create a fresh folder, adding -2, -3... if the name is already used."""
    os.makedirs(parent, exist_ok=True)
    name, n = experiment, 1
    while True:
        path = os.path.join(parent, name)
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1
            name = f"{experiment}-{n}"


def _last_step(path):
    """The step on the last complete line of metrics.csv, or None."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().split(b"\n")
    except OSError:
        return None
    for line in reversed(lines[:-1]):  # the last piece may be half written
        try:
            return int(float(line.split(b",", 1)[0]))
        except ValueError:
            continue
    return None


def _read_json(path, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _install_exception_hook():
    """Record uncaught exceptions in every open run, so its status says why it failed."""
    global _hook_installed
    with _hook_lock:
        if _hook_installed:
            return
        _hook_installed = True
        previous = sys.excepthook

        def hook(kind, value, tb):
            text = "".join(traceback.format_exception(kind, value, tb))
            for logger in list(_live):
                logger._failure = logger._failure or _tail(text)
            previous(kind, value, tb)

        sys.excepthook = hook


def _tail(text, lines=25):
    return "\n".join(text.rstrip().splitlines()[-lines:])


def _distributed():
    """This process's rank and the number of processes, in a distributed
    training job, or ``(0, 1)``.

    Only clear signs count: ``torch.distributed`` already set up, or ``RANK``
    with a ``WORLD_SIZE`` above 1, which torchrun, Accelerate, DeepSpeed and
    Kubernetes training jobs set. SLURM and MPI task numbers alone don't:
    they also number independent runs, such as a sweep started with
    ``srun -n 4``, and each of those must log.
    """
    dist = sys.modules.get("torch.distributed")
    try:
        if dist is not None and dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:
        pass
    try:
        world = int(os.environ.get("WORLD_SIZE", "1"))
        if world > 1:
            return int(os.environ["RANK"]), world
    except (KeyError, ValueError):
        pass
    return 0, 1


_told_quiet = False  # whether this process has said it won't log


def _tell_quiet(rank, world):
    """Say once, on stderr, that this rank won't log: silence would look like a bug.
    Not a warning, as training scripts often turn warnings off."""
    global _told_quiet
    if not _told_quiet:
        _told_quiet = True
        print(
            f"alag: not logging on rank {rank} of {world}; rank 0 logs. "
            "Pass all_ranks=True to log from every rank.",
            file=sys.stderr,
        )


class ALAG:
    """Logs one experiment to ``<root>/<group>/<experiment>/``.

    If that experiment already exists, a new one is created with a numeric
    suffix, so re-running a script never mixes two runs in the same charts.
    Pass ``resume=True`` to add to it instead.

    In distributed training, such as ``torchrun`` on several GPUs, only rank 0
    logs: on other ranks every call does nothing, and the process says so once
    on stderr. A job counts as distributed when ``torch.distributed`` is set
    up, or ``RANK`` and ``WORLD_SIZE`` say so. SLURM and MPI task numbers alone
    don't, so independent runs started with ``srun -n 4`` each log. Pass
    ``all_ranks=True`` to log from every process, each rank after 0 into
    ``<experiment>-rank<N>``.
    """

    def __new__(cls, *args, all_ranks=False, **kwargs):
        if cls is ALAG and not all_ranks:
            rank, world = _distributed()
            if rank > 0:
                _tell_quiet(rank, world)
                return object.__new__(_Quiet)
        return object.__new__(cls)

    def __init__(
        self,
        group,
        experiment,
        config=None,
        root="logs",
        tags=None,
        note=None,
        system_metrics=False,
        resume=False,
        total_steps=None,
        stall_after=None,
        record=True,
        all_ranks=False,
        console=True,
        notify=None,
        _attach=False,
    ):
        _check_segment("group", group)
        _check_segment("experiment", experiment)
        _notify.check(notify)
        self.rank = _distributed()[0]
        if all_ranks and self.rank > 0 and not _attach:
            experiment = f"{experiment}-rank{self.rank}"

        psutil = None
        if system_metrics:  # checked first, so a failure leaves no empty folder
            try:
                import psutil
            except ImportError:
                raise ImportError(
                    "system_metrics=True needs psutil: pip install 'alag[system]'"
                ) from None

        self.group = group
        self._group_path = os.path.join(root, group)
        existing = os.path.join(self._group_path, experiment)
        if _attach and not os.path.isfile(os.path.join(existing, "metrics.csv")):
            raise FileNotFoundError(f"no ALAG run at {existing}")
        appending = (resume or _attach) and os.path.isfile(os.path.join(existing, "metrics.csv"))
        if appending:
            self.path = existing
        else:
            self.path = _new_experiment_dir(self._group_path, experiment)
        self.experiment = os.path.basename(self.path)
        self._kind = ("attach" if _attach else "resume") if appending else "start"
        _register_root(root)

        if not appending or config is not None and not os.path.exists(self._file_path("config.json")):
            _write_json(self._file_path("config.json"), config or {})

        # A run that another process is still logging to keeps its status;
        # this logger only adds values, such as test scores from an evaluation.
        previous = _read_json(self._file_path("status.json"), {})
        alive = (
            previous.get("state") == "running"
            and time.time() - previous.get("heartbeat", 0) < 6 * _STATUS_INTERVAL
        )
        self._owns_status = not (appending and alive)

        self._closed = False
        self._failure = None
        self._total_steps = total_steps
        self._stall_after = stall_after
        self._started = time.time()
        last = _last_step(self._file_path("metrics.csv")) if appending else None
        self._auto_step = 0 if last is None else last + 1
        self._last_log = None
        self._calls = 0
        self._nonfinite = previous.get("nan") if appending and self._owns_status else None
        self._log_error = None
        self._warned = set()
        self._tree_peak = 0.0  # GB, from the system thread's samples
        self._watch_handles = []
        self._watch_ends = []  # each watch's last gradient norm, written at close
        self._ram_total = _ram_total_gb()
        self._latest = {}  # metric -> last value written, for messages
        self._notify = notify
        self._notices = collections.deque()  # (what happened, message) for the status thread
        self._told = {"nan"} if self._nonfinite else set()  # what a message was already sent about
        self._targets = {}
        self._read_targets()

        if tags:
            self.tag(*tags)
        if note is not None:
            self.note(note)

        self._session = None
        if record:
            self._session = _record.session(self._kind, self.path, self._session_number())
            self._session["started"] = self._started
            if appending and config is not None:
                self._session["config"] = config

            def add(run):
                run.setdefault("sessions", []).append(self._session)
                return run

            _update_json(self._file_path("run.json"), {}, add)

        metrics_path = self._file_path("metrics.csv")
        if not appending:
            with open(metrics_path, "w", newline="") as f:
                f.write("step,time,metric,value\n")
        self._pending = {}  # file name -> text that couldn't be written yet

        self._queue = collections.deque()
        self._stop = threading.Event()
        self._write_lock = threading.Lock()
        self._history = collections.deque()  # (time, step, calls) for speed and ETA
        self.event(self._kind, step=self._auto_step)

        self._lines = {"stdout": _console.Lines(), "stderr": _console.Lines()}
        self._console_size = 0
        self._sink = None
        if console and not _attach:
            if appending:
                self._queue.append(("c", "stdout", f"--- resumed {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n"))
            ref = weakref.ref(self)  # a logger that's dropped can still be collected

            def sink(name, text):
                logger = ref()
                if logger is not None and not logger._closed:
                    logger._queue.append(("c", name, text))

            self._sink = sink
            _console.start(sink)

        self._thread = threading.Thread(target=self._run, name="alag-writer", daemon=True)
        self._thread.start()
        self._status_thread = None
        if self._owns_status:
            self._write_status("running")
            self._status_thread = threading.Thread(
                target=self._heartbeat, name="alag-status", daemon=True
            )
            self._status_thread.start()

        self._system_thread = None
        if psutil is not None:
            self._system_thread = threading.Thread(
                target=self._watch_system, args=(psutil,), name="alag-system", daemon=True
            )
            self._system_thread.start()

        _install_exception_hook()
        _live.add(self)
        # A weak reference, so atexit doesn't keep every logger alive.
        ref = weakref.ref(self)
        self._atexit = lambda: (lambda s: s and s.close())(ref())
        atexit.register(self._atexit)

    @classmethod
    def attach(cls, path, **kwargs):
        """Add to an existing run, such as test scores from an evaluation script.

        ``path`` is the run's folder, for example ``logs/my-group/my-experiment``.
        """
        path = os.path.normpath(os.fspath(path))
        experiment = os.path.basename(path)
        group_path = os.path.dirname(path)
        root = os.path.dirname(group_path) or "."
        return cls(os.path.basename(group_path), experiment, root=root, _attach=True, **kwargs)

    def _file_path(self, name):
        return os.path.join(self.path, name)

    def _session_number(self):
        return len(_read_json(self._file_path("run.json"), {}).get("sessions", [])) + 1

    def _check_open(self):
        if self._closed:
            raise RuntimeError(f"this ALAG logger for {self.path} is closed")

    # ---------- logging ----------

    def log(self, metrics, step=None):
        """Queue scalars. Values may be numbers or one-element tensors.

        A GPU tensor isn't read here: that would make the training loop wait
        for the GPU. It's copied on the GPU instead, which doesn't wait, so
        changing the original in place afterwards can't change what's logged.
        The writer thread reads the copy.
        """
        if self._closed:
            self._check_open()
        if step is None:
            step = self._auto_step
        self._auto_step = step + 1

        items = list(metrics.items())
        for i, (key, value) in enumerate(items):
            kind = type(value)
            if kind is not float and kind is not int:
                detach = getattr(value, "detach", None)
                if detach is not None:
                    items[i] = (key, _snapshot(detach()))
        now = time.time()
        self._last_log = now
        self._calls += 1
        self._queue.append(("m", step, now, items))

    def log_image(self, name, image, step=None, dataformats=None):
        """Save an image from a file path, a matplotlib figure, a PIL image, or
        an array or tensor of pixels.

        Arrays are ``HWC`` (height, width, channels) or ``CHW``, guessed from the
        shape unless ``dataformats`` says; ``HW`` is greyscale. Floats are read
        as 0 to 1, as in TensorBoard. Arrays need numpy.

        This one runs on the calling thread: matplotlib isn't thread-safe, and
        a path may be overwritten as soon as this returns.
        """
        self._check_open()
        _check_image_name(name)
        if step is None:
            step = max(self._auto_step - 1, 0)

        folder = os.path.join(self.path, "images", *name.split("/"))
        os.makedirs(folder, exist_ok=True)

        if isinstance(image, (str, os.PathLike)):
            ext = os.path.splitext(os.fspath(image))[1].lower() or ".png"
            final = os.path.join(folder, f"{step}{ext}")
            tmp = final + ".tmp"
            shutil.copyfile(image, tmp)
        elif hasattr(image, "savefig"):
            final = os.path.join(folder, f"{step}.png")
            tmp = final + ".tmp"
            image.savefig(tmp, format="png", bbox_inches="tight")
        elif hasattr(image, "getpixel") and hasattr(image, "save"):  # PIL
            final = os.path.join(folder, f"{step}.png")
            tmp = final + ".tmp"
            image.save(tmp, format="PNG")
        elif hasattr(image, "shape"):
            final = os.path.join(folder, f"{step}.png")
            tmp = final + ".tmp"
            with open(tmp, "wb") as f:
                f.write(_png(image, dataformats))
        else:
            raise TypeError("image must be a file path, a matplotlib figure, a PIL image or an array")
        os.replace(tmp, final)  # the viewer never sees a half-written image

    def log_histogram(self, name, values, step=None, bins=64):
        """Log the spread of many values, such as a layer's weights or gradients.

        ``values`` is a tensor, a numpy array or a list. The viewer draws the
        median over steps with bands for the middle 68% and 96%. This waits for
        the GPU, so log histograms every so often, not every step.
        """
        self._check_open()
        if step is None:
            step = max(self._auto_step - 1, 0)
        record = {"step": step, "time": time.time(), "name": str(name)}
        record.update(_histogram(values, bins))
        self._queue.append(("h", record))

    def watch(self, model, every=100, log="gradients"):
        """Log histograms of a PyTorch model's gradients, weights or both
        (``log="gradients"``, ``"parameters"`` or ``"all"``) every ``every``
        training passes, plus the total gradient norm.

        A pass is a backward pass through the model in training mode. Forward
        passes under ``torch.no_grad()``, ones that never reach ``backward()``
        and evaluation don't count, and it doesn't matter how the model is
        called. Gradients are caught as backward computes them, so
        ``zero_grad`` doesn't hide them.
        """
        self._check_open()
        if log not in ("gradients", "parameters", "all"):
            raise ValueError('log must be "gradients", "parameters" or "all"')
        every = max(1, int(every))
        params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        want_grads = log in ("gradients", "all")
        want_weights = log in ("parameters", "all")
        # Each parameter's hook runs once per backward pass, so a parameter seen
        # again in the same pass means a new pass has begun. No forward hook is
        # needed. Plain variables keep the hook cheap: it runs for every
        # parameter on every pass.
        seen = [0] * len(params)  # the pass each parameter last had a gradient in
        passes, logging, norm, count, step = 0, False, 0.0, 0, 0

        def finish():
            """Write the total gradient norm of the pass that just ended."""
            nonlocal logging, norm, count
            if logging and count:  # straight to the queue: log() would move the step on
                self._queue.append(("m", step, time.time(), [("gradients/total_norm", math.sqrt(norm))]))
            logging, norm, count = False, 0.0, 0

        def begin():
            nonlocal passes, logging, step
            finish()
            passes += 1
            if (passes - 1) % every:
                return
            logging = True
            step = self._auto_step
            if want_weights:  # before the optimizer step, so the weights this pass used
                for name, param in params:
                    self.log_histogram(f"parameters/{name}", param, step=step)

        def grad_hook(index, name):
            def hook(grad):
                nonlocal norm, count
                if not model.training or self._closed:
                    return
                if seen[index] == passes:
                    begin()
                seen[index] = passes
                if logging and want_grads:
                    self.log_histogram(f"gradients/{name}", grad, step=step)
                    norm += float(grad.detach().float().pow(2).sum())
                    count += 1

            return hook

        self._watch_ends.append(finish)
        for index, (name, param) in enumerate(params):
            self._watch_handles.append(param.register_hook(grad_hook(index, name)))

    def log_sample(self, kind, input, output, expected=None, wrong=None, case=None, step=None):
        """Save one text sample, such as a model's answer, with its wrong part marked.

        ``wrong`` is a line number (counting from 1), a ``(start, end)`` character
        range in ``output``, or a list of these. Leave it out and give
        ``expected`` to mark the first line where ``output`` differs from it.
        ``case`` names the example, so the viewer can show the same one across
        runs; it defaults to ``input``.
        """
        self._check_open()
        if step is None:
            step = max(self._auto_step - 1, 0)
        output, input = str(output), str(input)
        expected = None if expected is None else str(expected)
        if wrong is None and expected is not None:
            wrong = _first_wrong_line(output, expected)
        self._queue.append(("s", {
            "step": step,
            "time": time.time(),
            "kind": str(kind),
            "case": input if case is None else str(case),
            "input": input,
            "output": output,
            "expected": expected,
            "wrong": _wrong_marks(wrong),
        }))

    def event(self, name, step=None, **details):
        """Record something that happened, such as ``"raise dial"``.

        Events show as markers on the charts and in the Events tab. ``details``
        are shown with it and must be JSON-friendly.
        """
        self._check_open()
        self._add_event("event", name, step, details)

    def text(self, message, step=None):
        """Record a line of text, like a print, in the run's Events tab."""
        self._check_open()
        self._add_event("text", str(message), step, {})

    def checkpoint(self, path, step=None, **metrics):
        """Record that a checkpoint was saved, with optional scores to go with it."""
        self._check_open()
        details = dict(metrics, path=os.fspath(path))
        try:
            details["size_mb"] = round(os.path.getsize(path) / 2**20, 2)
        except OSError:
            pass
        self._add_event("checkpoint", os.path.basename(os.fspath(path)), step, details)

    def save_file(self, path, name=None):
        """Copy a file into the run, such as a plot, a config or predictions.

        It's kept as ``files/<name>``, by default under its own name, and can be
        downloaded from the viewer's Run tab. ``name`` may contain slashes.
        Saving the same name again replaces it. Returns the copy's path.

        The copy is made before this returns, so the original can change after.
        """
        self._check_open()
        path = os.fspath(path)
        if os.path.isdir(path):
            raise IsADirectoryError(f"save_file takes one file, and {path} is a folder")
        name = os.path.basename(path) if name is None else name
        parts = name.split("/")
        if "\\" in name or any(p.startswith(".") or not p for p in parts):
            raise ValueError(f"invalid file name: {name!r}")
        final = os.path.join(self.path, "files", *parts)
        os.makedirs(os.path.dirname(final), exist_ok=True)
        tmp = os.path.join(os.path.dirname(final), f".{parts[-1]}.{os.getpid()}.tmp")
        try:
            shutil.copyfile(path, tmp)
            os.replace(tmp, final)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        return final

    def notify(self, message):
        """Send a message to the ``notify=`` address, such as "epoch 10 done".

        It goes out from a background thread within a few seconds. Without
        ``notify=`` it does nothing.
        """
        self._check_open()
        if self._notify is not None:
            self._notices.append(("", str(message)))

    def _add_event(self, kind, name, step, details):
        if step is None:
            step = max(self._auto_step - 1, 0)
        record = {"step": step, "time": time.time(), "kind": kind, "name": name}
        if details:
            record["details"] = details
        self._queue.append(("e", record))

    def progress(self, total_steps):
        """Set the step the run will end at, so the viewer and ``alag watch`` show an ETA."""
        self._total_steps = total_steps

    def add_config(self, values):
        """Add settings to the run's config, such as ones known only after it starts."""
        self._check_open()
        values = dict(values)
        _update_json(self._file_path("config.json"), {}, lambda config: {**config, **values})

    # ---------- run description ----------

    def tag(self, *tags):
        """Add tags to this experiment. They show up in the viewer's left panel."""

        def change(meta):
            meta["tags"] = _add_unique(meta.get("tags", []), tags)
            return meta

        _update_json(self._file_path("meta.json"), {}, change)

    def note(self, text):
        """Set this experiment's note, replacing any earlier one."""

        def change(meta):
            meta["note"] = text
            return meta

        _update_json(self._file_path("meta.json"), {}, change)

    def flag(self, metric, by_step, below=None, above=None):
        """Set a target for this group: ``metric`` should cross a value by a step.

        ``logger.flag("val/loss", below=0.5, by_step=1000)`` marks that point on
        the chart, and the viewer reports which experiments reached it in time.
        """
        if (below is None) == (above is None):
            raise ValueError("pass exactly one of below= or above=")
        flag = {
            "metric": metric,
            "direction": "below" if above is None else "above",
            "value": below if above is None else above,
            "step": by_step,
        }

        def change(flags):
            return flags if flag in flags else flags + [flag]

        _update_json(os.path.join(self._group_path, "flags.json"), [], change)
        self._read_targets()

    def section(self, name, *metrics):
        """Show these metrics' charts under a heading, for the whole group.

        ``logger.section("validation", "val/loss", "bleu")``. Metrics without a
        section go under the part of their name before the first slash.
        """

        def change(layout):
            layout.setdefault("sections", {}).update(dict.fromkeys(metrics, name))
            return layout

        _update_json(os.path.join(self._group_path, "layout.json"), {}, change)

    def pin(self, *names):
        """Keep these charts or images at the top of the page, for the whole group."""

        def change(layout):
            layout["pinned"] = _add_unique(layout.get("pinned", []), names)
            return layout

        _update_json(os.path.join(self._group_path, "layout.json"), {}, change)

    def pin_section(self, *names):
        """Keep these sections of charts at the top of the page, for the whole group.

        The section is pinned, not its charts, so metrics logged into it later
        are pinned too.
        """
        def change(layout):
            layout["pinned_sections"] = _add_unique(layout.get("pinned_sections", []), names)
            return layout

        self._change_layout(change)

    def hide(self, *names):
        """Move these charts out of the way, for the whole group. The viewer can show them again."""

        def change(layout):
            layout["hidden"] = _add_unique(layout.get("hidden", []), names)
            return layout

        self._change_layout(change)

    def overlay(self, name, *metrics, normalize=False):
        """Draw these metrics together on one chart called ``name``, for the whole group.

        ``logger.overlay("loss", "train/loss", "val/loss")``. With
        ``normalize=True`` each line is scaled to 0–1, for metrics whose
        scales differ.
        """
        if len(metrics) < 2:
            raise ValueError("an overlay needs at least two metrics")
        entry = {"name": name, "metrics": list(metrics), "normalize": bool(normalize)}

        def change(layout):
            overlays = [o for o in layout.get("overlays", []) if isinstance(o, dict) and o.get("name") != name]
            layout["overlays"] = overlays + [entry]
            return layout

        self._change_layout(change)

    def view(self, name, *charts):
        """Save a view called ``name`` showing only these charts, in this order, for the whole group.

        Charts are metric names or overlay names.
        """
        if not charts:
            raise ValueError("a view needs at least one chart")
        entry = {"name": name, "charts": list(charts)}

        def change(layout):
            views = [v for v in layout.get("views", []) if isinstance(v, dict) and v.get("name") != name]
            layout["views"] = views + [entry]
            return layout

        self._change_layout(change)

    def _change_layout(self, change):
        _update_json(os.path.join(self._group_path, "layout.json"), {}, change)

    def archive(self):
        """Hide this run in the viewer, ``alag status`` and exports. Nothing is moved."""
        _set_archived(self.path, True)

    def unarchive(self):
        """Show this run again after ``archive()``."""
        _set_archived(self.path, False)

    def goal(self, metric, direction):
        """Say whether lower (``"min"``) or higher (``"max"``) is better for a metric.

        The results table uses it to pick each run's best value. Names like
        ``loss`` and ``acc`` are guessed without it.
        """
        if direction not in _GOALS:
            raise ValueError('direction must be "min" or "max"')

        def change(layout):
            layout.setdefault("goals", {})[metric] = direction
            return layout

        _update_json(os.path.join(self._group_path, "layout.json"), {}, change)

    # ---------- finishing ----------

    def flush(self):
        """Write everything queued so far to disk."""
        with self._write_lock:
            self._drain()

    def close(self):
        """Flush and stop. Runs automatically when the program exits."""
        if self._closed:
            return
        for handle in self._watch_handles:
            handle.remove()
        for finish in self._watch_ends:
            finish()
        failed = self._failure is not None
        self._add_event("event", "fail" if failed else "finish", None, {})
        if self._sink is not None:
            _console.stop(self._sink)
            for name in self._lines:
                self._queue.append(("c", name, None))
        self._closed = True
        _live.discard(self)
        self._stop.set()
        self._thread.join()
        for thread in (self._status_thread, self._system_thread):
            if thread is not None:
                thread.join()
        try:
            self.flush()
        except Exception as error:  # never let logging hide the program's own exit
            self._note_error(error)
        ended = time.time()
        if self._session is not None:
            outcome = {"ended": ended, "outcome": "failed" if failed else "finished"}
            if failed:
                outcome["error"] = self._failure
            outcome["packages"] = _record._packages()  # torch may be imported after ALAG
            peak = self._peak_ram()
            if peak is not None:
                outcome["peak_ram_gb"] = round(peak, 3)

            def finish(run):
                for item in run.get("sessions", []):
                    if item.get("started") == self._session["started"] and item.get("pid") == self._session["pid"]:
                        item.update(outcome)
                return run

            try:
                _update_json(self._file_path("run.json"), {}, finish)
            except OSError as error:
                self._note_error(error)
        if self._owns_status:
            self._write_status("failed" if failed else "finished", ended=ended)
        self._send_notices()
        if failed:
            last = self._failure.strip().splitlines()[-1:] or ["failed"]
            self._send("failed", "\n".join([last[0], self._summary()]))
        elif self._nonfinite is not None and self._owns_status:
            self._send("finished, with NaN", self._summary())
        else:
            self._send("finished", self._summary())
        if self._log_error:
            warnings.warn(f"alag: some values for {self.path} couldn't be written: {self._log_error}")
        atexit.unregister(self._atexit)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is not None and self._failure is None:
            text = "".join(traceback.format_exception(kind, value, tb))
            self._failure = _tail(text)
            if self._sink is not None:  # Python prints it only after this logger has closed
                self._queue.append(("c", "stderr", text))
        self.close()

    def _peak_ram(self):
        """The most RAM this run has used, in GB: this process, or its whole
        tree when the system thread has measured more."""
        own = _peak_ram_gb()
        if own is None and not self._tree_peak:
            return None
        return max(own or 0.0, self._tree_peak)

    # ---------- messages ----------

    def _read_targets(self):
        """The group's flags by metric, to send a message when this run reaches one."""
        if self._notify is None:
            return
        targets = {}
        flags = _read_json(os.path.join(self._group_path, "flags.json"), [])
        for flag in flags if isinstance(flags, list) else []:
            if isinstance(flag, dict) and isinstance(flag.get("value"), (int, float)):
                targets.setdefault(flag.get("metric"), []).append(flag)
        self._targets = targets

    def _check_targets(self, metric, step, value):
        for flag in self._targets.get(metric, ()):
            key = ("flag", metric, flag.get("direction"), flag["value"], flag.get("step"))
            below = flag.get("direction") == "below"
            if key in self._told or not (value < flag["value"] if below else value > flag["value"]):
                continue
            self._told.add(key)
            by = flag.get("step")
            late = isinstance(by, (int, float)) and step > by
            self._notices.append((
                "reached a target" + (", late" if late else ""),
                f"{metric} is {value:.4g} at step {step:,}. The target was {flag.get('direction')} {flag['value']:g} by step {by:,}."
                if isinstance(by, (int, float)) else f"{metric} is {value:.4g} at step {step:,}.",
            ))

    def _look_for_trouble(self):
        """Queue a message when a value turns NaN or the training code goes quiet."""
        if self._nonfinite is not None and "nan" not in self._told:
            self._told.add("nan")
            bad = self._nonfinite
            value = "NaN" if bad["value"] == "nan" else str(bad["value"])
            self._notices.append(("hit " + value, f"{bad['metric']} was {value} at step {bad['step']:,}. The run is still going."))
        quiet = time.time() - (self._last_log or self._started)
        gap = self._log_interval()
        # The same limits the viewer uses to call a run stalled.
        limit = self._stall_after or max(600.0, 20 * gap if gap else 0)
        if quiet <= limit:
            self._told.discard("stalled")
        elif "stalled" not in self._told:
            self._told.add("stalled")
            self._notices.append(("stalled", f"No log() for {_duration(quiet)}, but the process is still alive.\n{self._summary()}"))

    def _log_interval(self):
        if len(self._history) < 2:
            return None
        first, last = self._history[0], self._history[-1]
        return (last[0] - first[0]) / (last[2] - first[2]) if last[2] > first[2] else None

    def _summary(self):
        """Such as "step 5,000 · 2h 14m · val/loss 0.41"."""
        parts = [f"step {max(self._auto_step - 1, 0):,}", _duration(time.time() - self._started)]
        names = [n for n in self._latest if not n.startswith("system/")]
        names.sort(key=lambda n: (not n.startswith(("val", "test", "eval")), "loss" not in n and "acc" not in n))
        parts += [f"{n} {self._latest[n]:.4g}" for n in names[:3]]
        return " · ".join(parts)

    def _send_notices(self):
        while self._notices:
            self._send(*self._notices.popleft())

    def _send(self, what, message):
        if self._notify is None:
            return
        name = f"{self.group}/{self.experiment}"
        details = {"run": name, "event": what or "message", "step": max(self._auto_step - 1, 0)}
        try:
            _notify.send(self._notify, f"{name} {what}".strip(), message, details)
        except Exception as error:  # a message that can't be sent never stops a run
            # The address may be a secret, so it isn't repeated here.
            self._warn_once(("notify",), f"couldn't send a notification: {type(error).__name__}. Later failures are skipped quietly.")

    # ---------- background work ----------

    def _run(self):
        while not self._stop.wait(_FLUSH_INTERVAL):
            try:
                self.flush()
            except Exception as error:  # the writer must outlive any one bad write
                self._note_error(error)

    def _note_error(self, error):
        message = f"{type(error).__name__}: {error}"
        if self._log_error is None:
            warnings.warn(f"alag: writing {self.path} failed, will retry: {message}")
        self._log_error = message

    def _warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(f"alag: {message}")

    def _drain(self):
        """Format everything queued and append it to the run's files.

        Each file gets one write per drain, opened for appending, so another
        process adding to the same run can't split a line.
        """
        queue = self._queue
        chunks = {
            "metrics.csv": io.StringIO(),
            "samples.jsonl": io.StringIO(),
            "events.jsonl": io.StringIO(),
            "histograms.jsonl": io.StringIO(),
            "console.log": io.StringIO(),
        }
        writer = csv.writer(chunks["metrics.csv"], lineterminator="\n")
        idle = set(self._lines)  # streams nothing was printed to since the last drain
        while queue:
            entry = queue.popleft()
            if entry[0] == "m":
                _, step, when, items = entry
                for key, value in items:
                    try:
                        value = float(value)  # blocks here for a GPU tensor
                    except Exception as error:
                        self._warn_once(
                            ("value", key),
                            f"skipped {key!r} at step {step}: {type(value).__name__} isn't a "
                            f"single number ({type(error).__name__}). Later bad values of it are skipped quietly.",
                        )
                        continue
                    if not math.isfinite(value) and self._nonfinite is None and not key.startswith("system/"):
                        self._nonfinite = {"metric": key, "step": step, "value": str(value)}
                    writer.writerow((step, f"{when:.3f}", key, value))
                    if self._notify is not None:
                        self._latest[key] = value
                        if key in self._targets:
                            self._check_targets(key, step, value)
            elif entry[0] == "c":
                idle.discard(entry[1])
                lines = self._lines[entry[1]]
                self._keep_output(lines.finish() if entry[2] is None else lines.feed(entry[2]), chunks["console.log"])
            else:
                name = {"s": "samples.jsonl", "e": "events.jsonl", "h": "histograms.jsonl"}[entry[0]]
                try:
                    line = json.dumps(entry[1], default=str)
                except (TypeError, ValueError) as error:
                    self._warn_once(("json", name), f"skipped a record for {name}: {error}")
                    continue
                chunks[name].write(line + "\n")
        for name in idle:
            self._keep_output(self._lines[name].settle(), chunks["console.log"])
        for name, chunk in chunks.items():
            text = self._pending.pop(name, "") + chunk.getvalue()
            if not text:
                continue
            try:
                with open(self._file_path(name), "a", newline="", encoding="utf-8", errors="replace") as f:
                    f.write(text)
            except OSError as error:
                self._pending[name] = text  # kept for the next try
                self._note_error(error)
            else:
                if self._log_error and not self._pending:
                    self._log_error = None

    def _keep_output(self, lines, out):
        for line in lines:
            if self._console_size > _console.MAX_BYTES:
                return
            self._console_size += len(line) + 1
            if self._console_size > _console.MAX_BYTES:
                line = f"--- output past {_console.MAX_BYTES // 1_000_000} MB isn't saved ---"
            out.write(line + "\n")

    def _heartbeat(self):
        while not self._stop.wait(_STATUS_INTERVAL):
            try:
                self._write_status("running")
                if self._notify is not None:
                    self._look_for_trouble()
            except Exception as error:
                self._note_error(error)
            # One per beat: a few slow sends in a row would delay the heartbeat
            # long enough for the run to look killed.
            if self._notices:
                self._send(*self._notices.popleft())

    def _write_status(self, state, ended=None):
        now = time.time()
        history = self._history
        history.append((now, self._auto_step, self._calls))
        while len(history) > 2 and now - history[0][0] > _RATE_WINDOW:
            history.popleft()
        status = {
            "state": state,
            "pid": os.getpid(),
            "host": _record.socket.gethostname(),
            "started": self._started,
            "heartbeat": now,
            "last_log": self._last_log,
            "step": max(self._auto_step - 1, 0),
            "total_steps": self._total_steps,
            "stall_after": self._stall_after,
            "nan": self._nonfinite,
            "log_error": self._log_error,
        }
        first = history[0]
        span = now - first[0]
        if span > 0 and self._calls > first[2]:
            status["log_interval"] = span / (self._calls - first[2])
            status["steps_per_second"] = (self._auto_step - first[1]) / span
        peak = self._peak_ram()
        if peak is not None:
            status["peak_ram_gb"] = round(peak, 3)
        if self._ram_total is not None:
            status["ram_total_gb"] = round(self._ram_total, 3)
        if ended is not None:
            status["ended"] = ended
        if state == "failed":
            status["error"] = self._failure
        _write_json(self._file_path("status.json"), status)

    def _watch_system(self, psutil):
        """Sample on this thread, so nothing here touches the training loop."""
        process = psutil.Process()
        psutil.cpu_percent()  # the first reading is meaningless, it starts the count
        gpus = True
        disk, disk_at = _disk_counters(psutil), time.perf_counter()
        while not self._stop.wait(_SYSTEM_INTERVAL):
            try:
                tree = _tree_ram_gb(psutil, process)
                items = [
                    ("system/cpu_percent", psutil.cpu_percent()),
                    ("system/ram_used_gb", psutil.virtual_memory().used / 2**30),
                    ("system/process_ram_gb", process.memory_info().rss / 2**30),
                    ("system/disk_used_percent", psutil.disk_usage(self.path).percent),
                ]
                before, before_at = disk, disk_at
                disk, disk_at = _disk_counters(psutil), time.perf_counter()
                span = disk_at - before_at
                if before and disk and span > 0:
                    # Counters restart when a disk is unplugged, so never below 0.
                    items.append(("system/disk_read_mb_s", max(0, disk[0] - before[0]) / 2**20 / span))
                    items.append(("system/disk_write_mb_s", max(0, disk[1] - before[1]) / 2**20 / span))
                if tree is not None:
                    items.append(("system/process_tree_ram_gb", tree))
                    self._tree_peak = max(self._tree_peak, tree)
                if gpus:
                    stats = _read_gpus()
                    gpus = stats is not None
                    items.extend((stats or {}).items())
            except Exception as error:
                self._warn_once(("system",), f"a system metrics sample failed: {error}")
                continue
            step = max(self._auto_step - 1, 0)
            self._queue.append(("m", step, time.time(), items))


def _disk_counters(psutil):
    """Bytes read from and written to every disk since boot, or None where unknown."""
    try:
        counters = psutil.disk_io_counters()
    except Exception:
        return None
    return counters and (counters.read_bytes, counters.write_bytes)


def _duration(seconds):
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, hours = seconds // 60, seconds // 3600
    if hours < 1:
        return f"{minutes}m"
    return f"{hours}h {minutes % 60}m" if hours < 48 else f"{hours // 24}d {hours % 24}h"


def _first_wrong_line(output, expected):
    """The first line, counting from 1, where ``output`` differs from ``expected``."""
    got, want = output.splitlines(), expected.splitlines()
    for number, (a, b) in enumerate(zip(got, want), start=1):
        if a != b:
            return number
    if len(got) != len(want):
        return min(len(got), len(want)) + 1
    return None


def _wrong_marks(wrong):
    """Turn ``wrong=`` into a list of {"line": n} and {"span": [start, end]}."""
    if wrong is None or wrong is False:
        return []
    if isinstance(wrong, int) and not isinstance(wrong, bool):
        return [{"line": wrong}]
    if isinstance(wrong, tuple) and len(wrong) == 2 and all(isinstance(v, int) for v in wrong):
        return [{"span": [wrong[0], wrong[1]]}]
    if isinstance(wrong, (list, tuple)):
        marks = []
        for item in wrong:
            marks.extend(_wrong_marks(item))
        return marks
    raise TypeError("wrong must be a line number, a (start, end) range, or a list of them")


def _add_unique(current, new):
    """``current`` with the items of ``new`` it lacks, in order, each once."""
    out = list(current) if isinstance(current, list) else []
    for item in new:
        if item not in out:
            out.append(item)
    return out


def _snapshot(tensor):
    """A value that later in-place changes to ``tensor`` can't affect.

    One-element CPU tensors are read now, which is cheap. GPU tensors are
    copied on the GPU, which doesn't make the caller wait. Anything bigger is
    left for the writer to warn about.
    """
    try:
        if tensor.numel() != 1:
            return tensor
        if tensor.device.type == "cpu":
            return float(tensor)
        return tensor.clone()
    except Exception:
        return tensor


class _Quiet(ALAG):
    """What ``ALAG(...)`` gives on ranks after 0: every call does nothing."""

    def __init__(self, group, experiment, *args, **kwargs):
        self.group, self.experiment, self.path = group, experiment, None
        self.rank = _distributed()[0]


def _nothing(self, *args, **kwargs):
    return None


for _name, _value in list(vars(ALAG).items()):
    if callable(_value) and not _name.startswith("_") and _name != "attach":
        setattr(_Quiet, _name, _nothing)
_Quiet.__exit__ = _nothing


def _histogram(values, bins):
    """Count, range, mean and equal-width bin counts of the finite values."""
    bins = max(1, int(bins))
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(values, torch.Tensor):
        x = values.detach().flatten().float()
        finite = torch.isfinite(x)
        x = x[finite]
        bad = int(finite.numel() - x.numel())
        if not x.numel():
            return {"count": 0, "nonfinite": bad}
        lo, hi = float(x.min()), float(x.max())
        counts = torch.histc(x, bins=bins, min=lo, max=hi).tolist() if hi > lo else [x.numel()]
        return _histogram_record(x.numel(), lo, hi, float(x.mean()), counts, bad)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        if hasattr(values, "detach"):
            values = values.detach().cpu().float().numpy()
        x = np.asarray(values, dtype=float).ravel()
        finite = np.isfinite(x)
        bad = int(x.size - finite.sum())
        x = x[finite]
        if not x.size:
            return {"count": 0, "nonfinite": bad}
        lo, hi = float(x.min()), float(x.max())
        counts = np.histogram(x, bins=bins, range=(lo, hi))[0].tolist() if hi > lo else [x.size]
        return _histogram_record(x.size, lo, hi, float(x.mean()), counts, bad)
    flat = []
    stack = [values]
    while stack:
        item = stack.pop()
        if isinstance(item, (list, tuple)):
            stack.extend(item)
        else:
            flat.append(float(item))
    good = [v for v in flat if math.isfinite(v)]
    bad = len(flat) - len(good)
    if not good:
        return {"count": 0, "nonfinite": bad}
    lo, hi = min(good), max(good)
    counts = [0] * bins if hi > lo else [len(good)]
    if hi > lo:
        for v in good:
            counts[min(int((v - lo) / (hi - lo) * bins), bins - 1)] += 1
    return _histogram_record(len(good), lo, hi, sum(good) / len(good), counts, bad)


def _histogram_record(count, lo, hi, mean, counts, bad):
    record = {"count": int(count), "min": lo, "max": hi, "mean": mean, "counts": [int(c) for c in counts]}
    if bad:
        record["nonfinite"] = bad
    return record


def _png(image, dataformats=None):
    """Encode an array or tensor of pixels as PNG, with only the standard library and numpy."""
    import numpy as np

    if hasattr(image, "detach"):
        image = image.detach().cpu()
        if not image.dtype.is_floating_point and str(image.dtype) != "torch.uint8":
            image = image.float()
        elif str(image.dtype) in ("torch.bfloat16", "torch.float16"):
            image = image.float()
        image = image.numpy()
    a = np.asarray(image)
    if dataformats is None:
        if a.ndim == 2:
            dataformats = "HW"
        elif a.ndim == 3 and a.shape[0] in (1, 3, 4) and a.shape[2] not in (1, 3, 4):
            dataformats = "CHW"
        else:
            dataformats = "HWC"
    dataformats = dataformats.upper()
    if dataformats == "HW":
        a = a[:, :, None]
    elif dataformats == "CHW":
        a = a.transpose(1, 2, 0)
    elif dataformats != "HWC":
        raise ValueError('dataformats must be "HWC", "CHW" or "HW"')
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4):
        raise ValueError(f"can't read an image from an array of shape {np.shape(image)}")
    if a.dtype.kind == "f":
        a = (np.clip(np.nan_to_num(a), 0, 1) * 255 + 0.5).astype(np.uint8)
    elif a.dtype.kind == "b":
        a = a.astype(np.uint8) * 255
    elif a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    height, width, channels = a.shape
    color = {1: 0, 2: 4, 3: 2, 4: 6}[channels]
    a = np.ascontiguousarray(a)
    raw = b"".join(b"\x00" + a[row].tobytes() for row in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


# ---------- memory ----------


def _peak_ram_gb():
    """This process's peak memory in GB, or None where it can't be read."""
    try:
        import resource
    except ImportError:
        return _windows_peak_gb()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    return peak / 2**30 if sys.platform == "darwin" else peak / 2**20


def _windows_peak_gb():
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            return None
        return counters.PeakWorkingSetSize / 2**30
    except Exception:
        return None


def _ram_total_gb():
    """The machine's RAM in GB, or None."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, ValueError, OSError):
        pass
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = Status()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys / 2**30
    except Exception:
        pass
    return None


def _tree_ram_gb(psutil, process):
    """RAM of this process and its children, such as DataLoader workers, in GB.

    On Linux each process's PSS counts shared pages once, split between the
    processes sharing them. Elsewhere it's this process's RSS plus the memory
    unique to each child, or the child's RSS where that can't be read (macOS
    only lets root read it).
    """
    try:
        children = process.children(recursive=True)
    except Exception:
        return None
    total = 0
    if sys.platform.startswith("linux"):
        for p in [process] + children:
            try:
                total += p.memory_full_info().pss
            except Exception:
                if p is process:
                    return None
        return total / 2**30
    try:
        total = process.memory_info().rss
    except Exception:
        return None
    for child in children:
        try:
            total += child.memory_full_info().uss
            continue
        except Exception:
            pass
        try:
            total += child.memory_info().rss
        except Exception:
            continue
    return total / 2**30


# ---------- registry of logs folders ----------


def _registry_file():
    """Where ``alag status --everywhere`` finds every logs folder used on this machine."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        return os.path.join(base, "alag", "roots") if base else None
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "alag", "roots")


def _register_root(root):
    """Add this logs folder to the registry once. Best effort: never stops a run."""
    if os.environ.get("ALAG_NO_REGISTRY"):
        return
    try:
        path = _registry_file()
        if not path:
            return
        folder = os.path.abspath(root)
        try:
            with open(path) as f:
                if folder in (line.strip() for line in f):
                    return
        except FileNotFoundError:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(folder + "\n")
    except OSError:
        pass


# ---------- archiving ----------


def _set_archived(path, archived):
    def change(meta):
        if archived:
            meta["archived"] = time.time()
        else:
            meta.pop("archived", None)
        return meta

    _update_json(os.path.join(path, "meta.json"), {}, change)


def _is_run(path):
    return os.path.isfile(os.path.join(path, "metrics.csv"))


def _runs_under(path):
    """Run folders under a path that is a run, a group or a whole logs folder."""
    if _is_run(path):
        return [path]
    try:
        children = sorted(os.path.join(path, n) for n in os.listdir(path) if not n.startswith("."))
    except OSError:
        return []
    children = [c for c in children if os.path.isdir(c)]
    if any(_is_run(c) for c in children):
        return [c for c in children if _is_run(c)]
    return [run for c in children for run in _runs_under(c) if os.path.dirname(os.path.dirname(run)) == path]


def _still_logging(path):
    """Whether a process may still be writing to this run, as the viewer decides it."""
    status = _read_json(os.path.join(path, "status.json"), None)
    if isinstance(status, dict):
        return status.get("state") == "running" and time.time() - status.get("heartbeat", 0) < 30
    try:
        return time.time() - os.path.getmtime(os.path.join(path, "metrics.csv")) < 15
    except OSError:
        return False


def _change_archived(paths, archived, include_live):
    changed = []
    for pattern in paths:
        pattern = os.fspath(pattern)
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
        for match in matches:
            for run in _runs_under(match):
                meta = _read_json(os.path.join(run, "meta.json"), {})
                if bool(isinstance(meta, dict) and meta.get("archived")) == archived:
                    continue
                if archived and not include_live and _still_logging(run):
                    warnings.warn(f"alag: skipped {run}, it's still running (pass include_live=True to archive it anyway)", stacklevel=3)
                    continue
                _set_archived(run, archived)
                changed.append(run)
    return changed


def archive(*paths, include_live=False):
    """Hide runs in the viewer, ``alag status`` and exports, without moving them.

    Each path is a run folder, a group folder (all its runs) or a pattern such
    as ``"logs/sweep-1/lr-*"``. Runs still going are skipped unless
    ``include_live=True``. Returns the run folders that changed.
    """
    return _change_archived(paths, True, include_live)


def unarchive(*paths):
    """Show runs again after ``archive()``. Takes the same paths. Returns the run folders that changed."""
    return _change_archived(paths, False, True)


# ---------- reading runs back ----------


def _flatten(config, prefix=""):
    out = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, name + "/"))
        else:
            out[name] = value
    return out


def load(path="logs", include_archived=False):
    """Read runs into a pandas DataFrame: one row per run and step.

    ``path`` is a run, a group or a whole logs folder. Columns are ``group``,
    ``run``, ``step``, ``time`` (seconds since the run's first value), one per
    metric, and one per setting as ``config/<name>``. Archived runs are left
    out unless ``include_archived=True``.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("alag.load needs pandas: pip install pandas") from None
    frames = []
    for run in _runs_under(os.fspath(path)):
        meta = _read_json(os.path.join(run, "meta.json"), {})
        if not include_archived and isinstance(meta, dict) and meta.get("archived"):
            continue
        try:
            long = pd.read_csv(os.path.join(run, "metrics.csv"), dtype={"metric": str}, on_bad_lines="skip")
        except (OSError, ValueError):
            continue
        long = long.dropna(subset=["step", "metric"])
        if long.empty:
            continue
        long["step"] = long["step"].astype("int64")
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        long = long.drop_duplicates(subset=["step", "metric"], keep="last")
        wide = long.pivot(index="step", columns="metric", values="value")
        wide.insert(0, "time", long.groupby("step")["time"].max() - long["time"].min())
        wide = wide.reset_index()
        wide.insert(0, "run", os.path.basename(run))
        wide.insert(0, "group", os.path.basename(os.path.dirname(run)))
        config = _read_json(os.path.join(run, "config.json"), {})
        for key, value in _flatten(config if isinstance(config, dict) else {}).items():
            wide[f"config/{key}"] = value if not isinstance(value, (list, tuple)) else str(value)
        frames.append(wide)
    if not frames:
        return pd.DataFrame(columns=["group", "run", "step", "time"])
    out = pd.concat(frames, ignore_index=True, sort=False)
    out.columns.name = None
    return out


# The same words as the viewer's; a test keeps them equal.
_LOWER = frozenset(
    "loss err error errors perplexity ppl wer cer mse mae rmse nll cost "
    "regret wrong fail failures latency time seconds".split()
)
_HIGHER = frozenset(
    "acc accuracy f1 bleu rouge auc precision recall score reward return map "
    "iou dice em exact correct pass win success".split()
)


def _guess_goal(metric):
    words = re.split(r"[^a-z0-9]+", metric.rsplit("/", 1)[-1].lower())
    if any(w in _LOWER for w in words):
        return "min"
    if any(w in _HIGHER or w.startswith("acc") for w in words):
        return "max"
    return None


def _ended_badly(run):
    """Whether a run failed, hit NaN or was killed, so its numbers stop early."""
    status = _read_json(os.path.join(run, "status.json"), None)
    if not isinstance(status, dict):
        return False
    killed = status.get("state") == "running" and time.time() - status.get("heartbeat", 0) > 30
    return status.get("state") == "failed" or bool(status.get("nan")) or killed


@dataclasses.dataclass(frozen=True)
class Best:
    """The run ``best()`` found, and where it did best."""

    path: str  #: the run's folder
    metric: str
    value: float
    step: int
    checkpoint: Optional[str]  #: the checkpoint logged nearest to that step, if any
    checkpoint_step: Optional[int]
    config: dict


def best(path, metric, direction=None, include_failed=False, include_archived=False):
    """The run with the best value of a metric, and its nearest checkpoint.

    ``path`` is a run, a group or a whole logs folder. ``direction`` is
    ``"min"`` or ``"max"``; without it, the group's ``logger.goal`` or the
    metric's name decides. Runs that failed, were killed or hit NaN are left
    out, as in the viewer, unless ``include_failed=True``.

    The checkpoint is the one from ``logger.checkpoint`` closest to the best
    step. Raises ``ValueError`` when no run logged the metric.
    """
    if direction not in (None,) + _GOALS:
        raise ValueError('direction must be "min" or "max"')
    found, skipped = None, 0
    for run in _runs_under(os.fspath(path)):
        meta = _read_json(os.path.join(run, "meta.json"), {})
        if not include_archived and isinstance(meta, dict) and meta.get("archived"):
            continue
        if direction is None:
            layout = _read_json(os.path.join(os.path.dirname(run), "layout.json"), {})
            goal = (layout.get("goals") or {}).get(metric) if isinstance(layout, dict) else None
            direction = goal if goal in _GOALS else _guess_goal(metric)
        point = _best_point(run, metric, direction)
        if point is None:
            continue
        if direction is None:
            raise ValueError(f"can't tell whether lower or higher {metric} is better; pass direction=\"min\" or \"max\"")
        if not include_failed and _ended_badly(run):
            skipped += 1
            continue
        if found is None or (point[0] < found[1][0] if direction == "min" else point[0] > found[1][0]):
            found = (run, point)
    if found is None:
        more = f" ({skipped} left out because they ended badly; include_failed=True counts them)" if skipped else ""
        raise ValueError(f"no run under {os.fspath(path)} has a value of {metric}{more}")
    run, (value, step) = found
    checkpoint = None
    try:
        with open(os.path.join(run, "events.jsonl"), encoding="utf-8") as f:
            for line in f:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                file = (event.get("details") or {}).get("path") if event.get("kind") == "checkpoint" else None
                if file and (checkpoint is None or abs(event["step"] - step) <= abs(checkpoint[1] - step)):
                    checkpoint = (file, event["step"])
    except OSError:
        pass
    config = _read_json(os.path.join(run, "config.json"), {})
    return Best(run, metric, value, step, *(checkpoint or (None, None)), config)


def _best_point(run, metric, direction):
    """(value, step) of the best finite value, or None if there isn't one."""
    out = None
    try:
        with open(os.path.join(run, "metrics.csv"), newline="", encoding="utf-8", errors="replace") as f:
            for row in csv.reader(f):
                if len(row) != 4 or row[2] != metric:
                    continue
                try:
                    value, step = float(row[3]), int(float(row[0]))
                except ValueError:
                    continue
                if math.isfinite(value) and (out is None or (value < out[0] if direction == "min" else value > out[0])):
                    out = (value, step)
    except OSError:
        pass
    return out


def find(path, where, include_archived=False):
    """The folders of the runs that match a search, newest first.

    ``alag.find("logs/sweep", "val/acc > 0.9 and lr < 1e-3")`` uses the same
    search as the viewer's filter box and ``alag status --where``.
    """
    command = [_binary(), "status", os.fspath(path), "--json", "--where", where]
    if include_archived:
        command.append("--all")
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise ValueError(done.stderr.strip().split("\n")[0].replace("error: ", "", 1))
    return [run["path"] for run in json.loads(done.stdout)["runs"]]


# ---------- notebooks ----------

_servers = {}  # absolute logs folder -> (process, port)


def _binary():
    if os.environ.get("ALAG_BINARY"):  # a development build
        return os.environ["ALAG_BINARY"]
    found = shutil.which("alag")
    if found:
        return found
    import sysconfig

    for scheme in (None, "posix_user", "nt_user"):
        try:
            folder = sysconfig.get_path("scripts", scheme) if scheme else sysconfig.get_path("scripts")
        except KeyError:
            continue
        for name in ("alag", "alag.exe"):
            candidate = os.path.join(folder, name)
            if os.path.isfile(candidate):
                return candidate
    raise FileNotFoundError("couldn't find the alag command; is alag installed in this environment?")


def _start_server(root, port):
    """Start ``alag`` for this folder once per notebook and return its port."""
    root = os.path.abspath(root)
    process, known = _servers.get(root, (None, None))
    if process is not None and process.poll() is None:
        return known
    process = subprocess.Popen(
        [_binary(), root, "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    found = {}

    def read():
        for line in process.stdout:
            if "localhost:" in line and "port" not in found:
                found["port"] = int(line.rsplit(":", 1)[1].strip().rstrip("/"))
                break
        for _ in process.stdout:  # keep the pipe drained
            pass

    threading.Thread(target=read, daemon=True).start()
    deadline = time.time() + 15
    while "port" not in found and process.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    if "port" not in found:
        process.kill()
        raise RuntimeError("alag didn't start; try running it in a terminal to see why")
    atexit.register(process.terminate)
    _servers[root] = (process, found["port"])
    return found["port"]


def show(root="logs", port=6100, height=650):
    """Show the viewer inside a Jupyter, VS Code or Colab notebook.

    The server starts once per logs folder and keeps running while the
    notebook's kernel does, so later calls just show it again.
    """
    port = _start_server(root, port)
    if "google.colab" in sys.modules:
        from google.colab import output

        output.serve_kernel_port_as_iframe(port, height=str(height))
        return
    from IPython.display import IFrame, display

    display(IFrame(src=f"http://localhost:{port}/", width="100%", height=height))
