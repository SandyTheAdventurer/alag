"""Copies what a script prints into its run's ``console.log``.

``sys.stdout`` and ``sys.stderr`` stay the same objects: only their ``write``
is wrapped, so loggers and progress bars that already hold them are caught too.
Output from C code and child processes doesn't pass through them and isn't.
"""

import re
import sys
import threading

MAX_BYTES = 20_000_000  # per run and session, so a runaway print can't fill the disk

_lock = threading.Lock()
_sinks = []  # functions called with (stream name, text)
_wrapped = []  # (stream, our write, the write it had as its own attribute or None)


def start(sink):
    """Send everything printed from now on to ``sink(name, text)`` as well."""
    with _lock:
        _sinks.append(sink)
        for name in ("stdout", "stderr"):
            stream = getattr(sys, name)
            if stream is None or any(s is stream and vars(s).get("write") is w for s, w, _ in _wrapped):
                continue
            _wrap(name, stream)


def _wrap(name, stream):
    try:
        original, own = stream.write, vars(stream).get("write")
    except (AttributeError, TypeError):
        return

    def write(text):
        result = original(text)
        if isinstance(text, str):
            for sink in tuple(_sinks):
                sink(name, text)
        return result

    try:
        stream.write = write
    except (AttributeError, TypeError):
        return  # a stream that can't be wrapped just isn't captured
    _wrapped.append((stream, write, own))


def stop(sink):
    """Undo ``start``. The last one to stop leaves the streams as they were."""
    with _lock:
        if sink in _sinks:
            _sinks.remove(sink)
        if _sinks:
            return
        for stream, write, own in _wrapped:
            if vars(stream).get("write") is write:  # else someone wrapped it after us
                if own is None:
                    del stream.write
                else:
                    stream.write = own
        _wrapped.clear()


_TOKENS = re.compile(
    r"(\r\n|\n|\r|\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_])"
)


class Lines:
    """Turns terminal output into plain lines, as they'd look at the end.

    A progress bar redraws its line with ``\\r``, and several bars also move the
    cursor up. Only what each line ends as is kept; colours are dropped. The
    first redraw of several bars can leave one old line behind, as nothing says
    beforehand that the cursor will move up.
    """

    _HOLD = 10  # lines kept back once something moves the cursor up to redraw them

    def __init__(self):
        self._rows = [""]
        self._at = 0
        self._fresh = False  # the next text starts at the left edge, over the old line
        self._moves = False

    def feed(self, text):
        for piece in _TOKENS.split(text):
            if not piece:
                continue
            if piece in ("\n", "\r\n"):
                self._at += 1
                if self._at == len(self._rows):
                    self._rows.append("")
                self._fresh = True
            elif piece == "\r":
                self._fresh = True
            elif piece[0] == "\x1b":
                if piece[1:2] == "[" and piece[-1] == "A":
                    self._moves = True
                    count = piece[2:-1]
                    self._at = max(0, self._at - (int(count) if count.isdigit() else 1))
            elif self._fresh:
                self._rows[self._at] = piece
                self._fresh = False
            else:
                self._rows[self._at] += piece
        return self._take(self._HOLD if self._moves else 0)

    def settle(self):
        """The lines held back, once output pauses: a killed process gets no later chance."""
        return self._take(0)

    def _take(self, hold):
        done = max(0, self._at - hold)
        out, self._rows = self._rows[:done], self._rows[done:]
        self._at -= done
        return [line.rstrip() for line in out]

    def finish(self):
        out = [line.rstrip() for line in self._rows]
        self.__init__()
        while out and not out[-1]:
            out.pop()
        return out
