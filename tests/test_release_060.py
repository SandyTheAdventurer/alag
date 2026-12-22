"""Console output, messages, saved files, disk metrics, best() and find()."""

import http.server
import json
import os
import subprocess
import sys
import threading
import time

import pytest

import alag
from alag import ALAG, _console, _notify, logger as logger_module


def console_of(run):
    with open(os.path.join(run.path, "console.log"), encoding="utf-8") as f:
        return f.read()


def feed(*texts):
    lines = _console.Lines()
    out = [line for text in texts for line in lines.feed(text)]
    return out + lines.finish()


def test_lines_keep_what_a_terminal_would_end_up_showing():
    assert feed("a\nb") == ["a", "b"]
    assert feed("a\r\nb\r\n") == ["a", "b"]
    assert feed("\r 1%", "\r50%", "\r100%\n", "done\n") == ["100%", "done"]
    assert feed("\x1b[31mred\x1b[0m\n") == ["red"]
    # Two tqdm bars: the second one's line is drawn, then the cursor goes back up.
    assert feed("\rA1", "\n", "\rB1", "\x1b[A", "\rA2", "\n", "\rB2", "\x1b[A", "\n\n") == ["A1", "A2", "B2"]
    held = _console.Lines()
    assert held.feed("a\n\x1b[Ab\nc\nd") == [] and held.settle() == ["b", "c"] and held.finish() == ["d"]


def test_console_output_is_saved(tmp_path, capsys):
    before = sys.stdout.write
    run = ALAG("g", "e", root=str(tmp_path))
    print("hello")
    print("oops", file=sys.stderr)
    print("no newline at the end", end="")
    run.close()
    print("after")
    assert sys.stdout.write == before
    assert "hello" in capsys.readouterr().out
    text = console_of(run)
    assert sorted(text.splitlines()) == ["hello", "no newline at the end", "oops"]


def test_console_can_be_turned_off_and_two_runs_both_get_it(tmp_path):
    quiet = ALAG("g", "quiet", root=str(tmp_path), console=False)
    a = ALAG("g", "a", root=str(tmp_path))
    b = ALAG("g", "b", root=str(tmp_path))
    print("both")
    a.close()
    print("only b")
    b.close()
    quiet.close()
    assert console_of(a) == "both\n"
    assert console_of(b) == "both\nonly b\n"
    assert not os.path.exists(os.path.join(quiet.path, "console.log"))


def test_console_stops_at_its_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(_console, "MAX_BYTES", 100)
    run = ALAG("g", "e", root=str(tmp_path))
    for i in range(50):
        print("line", i)
    run.close()
    assert len(console_of(run)) < 200
    assert console_of(run).count("isn't saved") == 1


@pytest.mark.parametrize("body", ["raise RuntimeError('boom')", "with run: raise RuntimeError('boom')"])
def test_a_crash_ends_up_in_the_console_log(tmp_path, body):
    code = f"from alag import ALAG\nrun = ALAG('g', 'e', root={str(tmp_path)!r})\nprint('start')\n{body}\n"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert "boom" in done.stderr
    text = (tmp_path / "g" / "e" / "console.log").read_text(encoding="utf-8")
    assert text.startswith("start\n") and text.count("RuntimeError: boom") == 1


def test_messages(tmp_path):
    got = []
    run = ALAG("g", "e", root=str(tmp_path), notify=lambda title, message: got.append((title, message)))
    run.flag("val/loss", below=0.5, by_step=10)
    run.log({"val/loss": 0.9}, step=1)
    run.log({"val/loss": 0.4}, step=2)
    run.log({"val/loss": 0.3}, step=3)
    run.notify("halfway")
    run.log({"other": float("nan")}, step=4)
    run.flush()
    run._look_for_trouble()
    run._look_for_trouble()
    run.close()
    titles = [title for title, _ in got]
    assert titles == ["g/e", "g/e reached a target", "g/e hit NaN", "g/e finished, with NaN"]
    assert "0.4 at step 2" in got[1][1] and "below 0.5 by step 10" in got[1][1]
    assert "val/loss 0.3" in got[-1][1]


def test_message_when_stalled_once_per_stall(tmp_path):
    got = []
    run = ALAG("g", "e", root=str(tmp_path), stall_after=60, notify=lambda *m: got.append(m[0]))
    run.log({"a": 1})
    run._last_log -= 100
    run._look_for_trouble()
    run._look_for_trouble()
    run.log({"a": 1})
    run._look_for_trouble()
    run._last_log -= 100
    run._look_for_trouble()
    run.close()
    assert got == ["g/e stalled", "g/e stalled", "g/e finished"]


def test_messages_over_http_and_failures_never_raise(tmp_path):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}/secret"
    try:
        with pytest.raises(ValueError):
            with ALAG("g", "e", root=str(tmp_path), notify=address) as run:
                run.log({"loss": 1.0})
                raise ValueError("bad batch")
    finally:
        server.shutdown()
        server.server_close()
    assert seen[0]["event"] == "failed" and seen[0]["run"] == "g/e"
    assert "ValueError: bad batch" in seen[0]["message"]
    with pytest.warns(UserWarning, match="couldn't send a notification") as caught:
        ALAG("g", "f", root=str(tmp_path), notify=address).close()
    assert "secret" not in str(caught[0].message)


def test_message_formats():
    body, headers = _notify._request("https://ntfy.sh/t", "g/e finished", "step 5", {})
    assert body == b"step 5" and headers == {"Title": "g/e finished"}
    body, headers = _notify._request("https://ntfy.sh/t", "g/é", "step 5", {})
    assert body.decode() == "g/é\nstep 5" and headers == {}
    assert b'"text"' in _notify._request("https://hooks.slack.com/x", "a", "b", {})[0]
    assert b'"content"' in _notify._request("https://discord.com/api/webhooks/x", "a", "b", {})[0]
    for bad in ("ntfy.sh/topic", "file:///etc/passwd"):
        with pytest.raises(ValueError):
            _notify.check(bad)


def test_save_file(tmp_path):
    source = tmp_path / "preds.csv"
    source.write_text("1")
    with ALAG("g", "e", root=str(tmp_path / "logs")) as run:
        saved = run.save_file(source)
        source.write_text("2")
        run.save_file(source, name="eval/last.csv")
        for bad in ("../x", "/x", "a//b", ".hidden", "a\\b"):
            with pytest.raises(ValueError):
                run.save_file(source, name=bad)
        with pytest.raises(IsADirectoryError):
            run.save_file(tmp_path)
        with pytest.raises(FileNotFoundError):
            run.save_file(tmp_path / "missing")
    files = os.path.join(run.path, "files")
    assert open(saved).read() == "1"
    assert open(os.path.join(files, "eval", "last.csv")).read() == "2"
    assert sorted(os.listdir(files)) == ["eval", "preds.csv"]


def test_disk_metrics(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(logger_module, "_SYSTEM_INTERVAL", 0.1)
    monkeypatch.setattr(logger_module, "_read_gpus", lambda: None)
    run = ALAG("g", "e", root=str(tmp_path), system_metrics=True)
    path = os.path.join(run.path, "metrics.csv")
    deadline = time.time() + 20
    while time.time() < deadline:
        run.flush()
        if "system/disk_used_percent" in open(path).read():
            break
        time.sleep(0.05)
    run.close()
    assert "system/disk_used_percent" in open(path).read()


def sweep(tmp_path):
    for name, lr, accs in (("a", 0.1, [0.5, 0.8, 0.7]), ("b", 0.01, [0.6, 0.9, 0.85])):
        with ALAG("g", name, root=str(tmp_path), config={"optim": {"lr": lr}}) as run:
            for step, acc in enumerate(accs):
                run.log({"val/acc": acc, "odd": acc}, step=step)
                run.checkpoint(f"{name}-{step}.pt", step=step)
    with pytest.raises(RuntimeError):
        with ALAG("g", "crashed", root=str(tmp_path)) as run:
            run.log({"val/acc": 0.99}, step=0)
            raise RuntimeError
    return str(tmp_path / "g")


def test_best(tmp_path):
    group = sweep(tmp_path)
    top = alag.best(group, "val/acc")
    assert (os.path.basename(top.path), top.value, top.step) == ("b", 0.9, 1)
    assert (top.checkpoint, top.checkpoint_step) == ("b-1.pt", 1)
    assert top.config == {"optim": {"lr": 0.01}}
    assert alag.best(group, "val/acc", "min").value == 0.5
    crashed = alag.best(group, "val/acc", include_failed=True)
    assert crashed.value == 0.99 and crashed.checkpoint is None
    with pytest.raises(ValueError, match="direction"):
        alag.best(group, "odd")
    with pytest.raises(ValueError, match="no run"):
        alag.best(group, "missing")


def test_goal_words_match_the_server():
    source = open(os.path.join(os.path.dirname(__file__), "..", "src", "series.rs"), encoding="utf-8").read()
    for name, words in (("LOWER", logger_module._LOWER), ("HIGHER", logger_module._HIGHER)):
        inner = source.split(f"pub const {name}: [&str; ")[1].split("= [")[1].split("]")[0]
        assert {w.strip().strip('"') for w in inner.split(",") if w.strip()} == words


def test_find(tmp_path):
    group = sweep(tmp_path)

    def names(where):
        return sorted(os.path.basename(p) for p in alag.find(group, where))

    assert names("val/acc > 0.85 and lr < 0.05") == ["b"]
    assert names("lr >= 0.01") == ["a", "b"]
    assert names("state = failed") == ["crashed"]
    with pytest.raises(ValueError, match="value is missing"):
        alag.find(group, "lr >")


def test_quiet_ranks_accept_the_new_calls(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")
    run = ALAG("g", "e", root=str(tmp_path), notify="https://ntfy.sh/x")
    assert run.save_file("missing") is None and run.notify("x") is None
