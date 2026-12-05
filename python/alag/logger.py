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
import io
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
import warnings
import weakref

from . import _record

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


class ALAG:
    """Logs one experiment to ``<root>/<group>/<experiment>/``.

    If that experiment already exists, a new one is created with a numeric
    suffix, so re-running a script never mixes two runs in the same charts.
    Pass ``resume=True`` to add to it instead.
    """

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
        _attach=False,
    ):
        _check_segment("group", group)
        _check_segment("experiment", experiment)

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
        """Queue scalars. Values may be numbers or 0-d tensors.

        Tensors are detached here, not read: reading a GPU tensor would make
        the training loop wait for the GPU. The writer thread reads them.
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
                    items[i] = (key, detach())
        now = time.time()
        self._last_log = now
        self._calls += 1
        self._queue.append(("m", step, now, items))

    def log_image(self, name, image, step=None):
        """Save an image from a file path or a matplotlib figure.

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
        else:
            raise TypeError("image must be a file path or a matplotlib figure")
        os.replace(tmp, final)  # the viewer never sees a half-written image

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

    # ---------- run description ----------

    def tag(self, *tags):
        """Add tags to this experiment. They show up in the viewer's left panel."""

        def change(meta):
            current = meta.get("tags", [])
            meta["tags"] = current + [t for t in tags if t not in current]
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
            pinned = layout.get("pinned", [])
            layout["pinned"] = pinned + [n for n in names if n not in pinned]
            return layout

        _update_json(os.path.join(self._group_path, "layout.json"), {}, change)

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
        failed = self._failure is not None
        self._add_event("event", "fail" if failed else "finish", None, {})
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
        if self._log_error:
            warnings.warn(f"alag: some values for {self.path} couldn't be written: {self._log_error}")
        atexit.unregister(self._atexit)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is not None and self._failure is None:
            self._failure = _tail("".join(traceback.format_exception(kind, value, tb)))
        self.close()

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
        chunks = {"metrics.csv": io.StringIO(), "samples.jsonl": io.StringIO(), "events.jsonl": io.StringIO()}
        writer = csv.writer(chunks["metrics.csv"], lineterminator="\n")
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
            else:
                name = "samples.jsonl" if entry[0] == "s" else "events.jsonl"
                try:
                    line = json.dumps(entry[1], default=str)
                except (TypeError, ValueError) as error:
                    self._warn_once(("json", name), f"skipped a record for {name}: {error}")
                    continue
                chunks[name].write(line + "\n")
        for name, chunk in chunks.items():
            text = self._pending.pop(name, "") + chunk.getvalue()
            if not text:
                continue
            try:
                with open(self._file_path(name), "a", newline="") as f:
                    f.write(text)
            except OSError as error:
                self._pending[name] = text  # kept for the next try
                self._note_error(error)
            else:
                if self._log_error and not self._pending:
                    self._log_error = None

    def _heartbeat(self):
        while not self._stop.wait(_STATUS_INTERVAL):
            try:
                self._write_status("running")
            except Exception as error:
                self._note_error(error)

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
        while not self._stop.wait(_SYSTEM_INTERVAL):
            try:
                items = [
                    ("system/cpu_percent", psutil.cpu_percent()),
                    ("system/ram_used_gb", psutil.virtual_memory().used / 2**30),
                    ("system/process_ram_gb", process.memory_info().rss / 2**30),
                ]
                if gpus:
                    stats = _read_gpus()
                    gpus = stats is not None
                    items.extend((stats or {}).items())
            except Exception as error:
                self._warn_once(("system",), f"a system metrics sample failed: {error}")
                continue
            step = max(self._auto_step - 1, 0)
            self._queue.append(("m", step, time.time(), items))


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
