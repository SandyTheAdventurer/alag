import csv
import json
import os
import time

import pytest

from alag import ALAG, logger as logger_module


def rows(logger):
    with open(os.path.join(logger.path, "metrics.csv"), newline="") as f:
        return list(csv.DictReader(f))


def test_layout_and_config(tmp_path):
    with ALAG("g", "e", config={"lr": 0.1}, root=tmp_path) as logger:
        logger.log({"loss": 1.5}, step=3)
    assert json.load(open(tmp_path / "g" / "e" / "config.json")) == {"lr": 0.1}
    assert rows(logger) == [
        {"step": "3", "time": rows(logger)[0]["time"], "metric": "loss", "value": "1.5"}
    ]


def test_rerun_gets_a_new_folder(tmp_path):
    with ALAG("g", "e", root=tmp_path) as first, ALAG("g", "e", root=tmp_path) as second:
        pass
    assert first.experiment == "e"
    assert second.experiment == "e-2"


def test_new_metric_and_awkward_name(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log({"a": 1})
        logger.log({"b,with \"quotes\"": 2})
    assert [r["metric"] for r in rows(logger)] == ["a", 'b,with "quotes"']
    assert [r["step"] for r in rows(logger)] == ["0", "1"]


def test_nan_is_kept_and_non_scalars_are_skipped(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log({"bad": float("nan"), "text": "hello", "ok": 1})
    assert [(r["metric"], r["value"]) for r in rows(logger)] == [
        ("bad", "nan"),
        ("ok", "1.0"),
    ]


def test_background_thread_writes_without_close(tmp_path):
    logger = ALAG("g", "e", root=tmp_path)
    logger.log({"a": 1})
    time.sleep(1.5)
    assert len(rows(logger)) == 1
    logger.close()


def test_torch_tensor(tmp_path):
    torch = pytest.importorskip("torch")
    with ALAG("g", "e", root=tmp_path) as logger:
        loss = (torch.ones(1, requires_grad=True) * 2).sum()
        logger.log({"loss": loss})
    assert rows(logger)[0]["value"] == "2.0"


def test_image_from_path_and_figure(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    source = tmp_path / "in.png"
    source.write_bytes(b"fake")
    fig = plt.figure()
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log_image("val/a", source, step=5)
        logger.log_image("b", fig, step=7)
    images = tmp_path / "g" / "e" / "images"
    assert (images / "val" / "a" / "5.png").read_bytes() == b"fake"
    assert (images / "b" / "7.png").stat().st_size > 0


@pytest.mark.parametrize("group", ["", "..", "a/b"])
def test_bad_names(tmp_path, group):
    with pytest.raises(ValueError):
        ALAG(group, "e", root=tmp_path)


def test_tags_and_note(tmp_path):
    with ALAG("g", "e", root=tmp_path, tags=["a"], note="first") as logger:
        logger.tag("b", "a")
        logger.note("second")
    meta = json.load(open(tmp_path / "g" / "e" / "meta.json"))
    assert meta == {"tags": ["a", "b"], "note": "second"}


def test_flags_are_shared_by_the_group_without_duplicates(tmp_path):
    with ALAG("g", "e", root=tmp_path) as first, ALAG("g", "f", root=tmp_path) as second:
        first.flag("val/loss", below=0.5, by_step=1000)
        second.flag("val/loss", below=0.5, by_step=1000)
        second.flag("acc", above=0.9, by_step=2000)
    assert json.load(open(tmp_path / "g" / "flags.json")) == [
        {"metric": "val/loss", "direction": "below", "value": 0.5, "step": 1000},
        {"metric": "acc", "direction": "above", "value": 0.9, "step": 2000},
    ]


def test_flag_needs_one_direction(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        with pytest.raises(ValueError):
            logger.flag("a", by_step=1)
        with pytest.raises(ValueError):
            logger.flag("a", by_step=1, below=1, above=2)


def test_sections_and_pins_are_shared_by_the_group(tmp_path):
    with ALAG("g", "e", root=tmp_path) as first, ALAG("g", "f", root=tmp_path) as second:
        first.section("validation", "val/loss", "bleu")
        first.pin("val/loss")
        second.pin("val/loss", "confusion-matrix")
        second.section("other", "bleu")
    assert json.load(open(tmp_path / "g" / "layout.json")) == {
        "sections": {"val/loss": "validation", "bleu": "other"},
        "pinned": ["val/loss", "confusion-matrix"],
    }


def test_system_metrics_are_off_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(logger_module, "_SYSTEM_INTERVAL", 0.01)
    with ALAG("g", "e", root=tmp_path) as logger:
        time.sleep(0.1)
    assert logger._system_thread is None
    assert rows(logger) == []


def test_system_metrics_use_the_latest_step(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(logger_module, "_SYSTEM_INTERVAL", 0.01)
    monkeypatch.setattr(
        logger_module, "_read_gpus", lambda: {"system/gpu0_util_percent": 50.0}
    )
    with ALAG("g", "e", root=tmp_path, system_metrics=True) as logger:
        logger.log({"loss": 1}, step=40)
        time.sleep(0.2)
    system = [r for r in rows(logger) if r["metric"].startswith("system/")]
    # Some containers don't report disk traffic.
    assert {r["metric"] for r in system} - {"system/disk_read_mb_s", "system/disk_write_mb_s"} == {
        "system/cpu_percent",
        "system/ram_used_gb",
        "system/process_ram_gb",
        "system/process_tree_ram_gb",
        "system/disk_used_percent",
        "system/gpu0_util_percent",
    }
    assert {r["step"] for r in system} == {"40"}


def test_system_metrics_keep_going_without_a_gpu(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    calls = []
    monkeypatch.setattr(logger_module, "_SYSTEM_INTERVAL", 0.01)
    monkeypatch.setattr(logger_module, "_read_gpus", lambda: calls.append(1))
    with ALAG("g", "e", root=tmp_path, system_metrics=True) as logger:
        time.sleep(0.2)
    assert len(calls) == 1  # no nvidia-smi, so it isn't tried again
    assert any(r["metric"] == "system/cpu_percent" for r in rows(logger))


def test_missing_psutil_fails_early_and_leaves_no_folder(tmp_path, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "psutil", None)
    with pytest.raises(ImportError, match="alag\\[system\\]"):
        ALAG("g", "e", root=tmp_path, system_metrics=True)
    assert not (tmp_path / "g").exists()


def test_gpu_output_is_parsed_and_unavailable_fields_are_skipped():
    assert logger_module._parse_gpus("40, 2048, 61, [N/A]\n0, 512, 35, 12.5\n") == {
        "system/gpu0_util_percent": 40.0,
        "system/gpu0_memory_gb": 2.0,
        "system/gpu0_temperature_c": 61.0,
        "system/gpu1_util_percent": 0.0,
        "system/gpu1_memory_gb": 0.5,
        "system/gpu1_temperature_c": 35.0,
        "system/gpu1_power_w": 12.5,
    }


# ---------- bugs fixed in 0.2.0 ----------


class Exploding:
    def __float__(self):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")


def test_one_bad_value_doesnt_stop_writing(tmp_path):
    logger = ALAG("g", "e", root=tmp_path)
    with pytest.warns(UserWarning, match="skipped 'bad'"):
        logger.log({"bad": Exploding(), "ok": 1})
        logger.flush()
    logger.log({"ok": 2})
    time.sleep(1.5)  # written by the background thread, not by close()
    assert [r["value"] for r in rows(logger)] == ["1.0", "2.0"]
    logger.close()


def test_dropped_values_warn_once_per_metric(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        with pytest.warns(UserWarning) as caught:
            logger.log({"acc": None})
            logger.log({"acc": None, "pair": [1, 2]})
            logger.flush()
    assert len([w for w in caught if "alag" in str(w.message)]) == 2


def test_write_failures_are_retried(tmp_path, monkeypatch):
    real_open = open
    failures = []

    def flaky_open(path, mode="r", *args, **kwargs):
        if "a" in mode and not failures:
            failures.append(path)
            raise OSError(28, "No space left on device")
        return real_open(path, mode, *args, **kwargs)

    logger = ALAG("g", "e", root=tmp_path)
    monkeypatch.setattr(logger_module, "open", flaky_open, raising=False)
    logger.log({"a": 1})
    with pytest.warns(UserWarning, match="No space left"):
        logger.flush()
    assert rows(logger) == []
    logger.flush()
    assert [r["metric"] for r in rows(logger)] == ["a"]
    logger.close()


def test_log_after_close_raises(tmp_path):
    logger = ALAG("g", "e", root=tmp_path)
    logger.close()
    with pytest.raises(RuntimeError, match="closed"):
        logger.log({"a": 1})


def test_one_failed_gpu_read_doesnt_stop_gpu_metrics(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    answers = iter([{}, {"system/gpu0_util_percent": 5.0}])
    monkeypatch.setattr(logger_module, "_SYSTEM_INTERVAL", 0.01)
    monkeypatch.setattr(logger_module, "_read_gpus", lambda: next(answers, {"system/gpu0_util_percent": 5.0}))
    with ALAG("g", "e", root=tmp_path, system_metrics=True) as logger:
        time.sleep(0.2)
    assert any(r["metric"] == "system/gpu0_util_percent" for r in rows(logger))


def test_corrupt_group_file_is_kept(tmp_path):
    (tmp_path / "g").mkdir()
    (tmp_path / "g" / "layout.json").write_text('{"pinned": ["a"],}')
    with ALAG("g", "e", root=tmp_path) as logger:
        with pytest.warns(UserWarning, match="wasn't valid JSON"):
            logger.pin("b")
    kept = list((tmp_path / "g").glob("layout.json.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_text() == '{"pinned": ["a"],}'
    assert json.load(open(tmp_path / "g" / "layout.json")) == {"pinned": ["b"]}


# ---------- status ----------


def status(logger):
    return json.load(open(os.path.join(logger.path, "status.json")))


def test_status_tracks_the_run(tmp_path):
    logger = ALAG("g", "e", root=tmp_path, total_steps=100, stall_after=60)
    assert status(logger)["state"] == "running"
    logger.log({"loss": 1}, step=7)
    logger.close()
    final = status(logger)
    assert final["state"] == "finished"
    assert final["step"] == 7 and final["total_steps"] == 100 and final["stall_after"] == 60
    assert final["last_log"] is not None and final["ended"] >= final["started"]


def test_exception_in_with_block_marks_the_run_failed(tmp_path):
    with pytest.raises(ZeroDivisionError):
        with ALAG("g", "e", root=tmp_path) as logger:
            1 / 0
    final = status(logger)
    assert final["state"] == "failed"
    assert "ZeroDivisionError" in final["error"]
    assert json.load(open(os.path.join(logger.path, "run.json")))["sessions"][0]["outcome"] == "failed"


def test_first_nan_is_recorded(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log({"loss": 1.0}, step=1)
        logger.log({"loss": float("nan")}, step=2)
        logger.log({"loss": float("inf")}, step=3)
    assert status(logger)["nan"] == {"metric": "loss", "step": 2, "value": "nan"}


def run_script(tmp_path, body):
    import subprocess
    import sys
    import textwrap

    script = tmp_path / "train.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {os.path.abspath("python")!r})
        from alag import ALAG
        logger = ALAG("g", "e", root={str(tmp_path / "logs")!r})
        logger.log({{"loss": 1.0}}, step=1)
    """) + textwrap.dedent(body))
    return subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)


def test_uncaught_exception_marks_the_run_failed(tmp_path):
    result = run_script(tmp_path, 'raise ValueError("bad batch")\n')
    assert result.returncode == 1 and "bad batch" in result.stderr
    final = json.load(open(tmp_path / "logs" / "g" / "e" / "status.json"))
    assert final["state"] == "failed" and "ValueError: bad batch" in final["error"]


def test_killed_run_is_left_running_without_a_heartbeat(tmp_path):
    # os._exit skips every exit handler, as a kill does, and works on Windows too.
    result = run_script(tmp_path, "import os; logger.flush(); os._exit(9)\n")
    assert result.returncode != 0
    final = json.load(open(tmp_path / "logs" / "g" / "e" / "status.json"))
    assert final["state"] == "running"  # the viewer and alag watch see the stale heartbeat


# ---------- resume and attach ----------


def test_resume_adds_to_the_run_and_continues_the_step(tmp_path):
    with ALAG("g", "e", root=tmp_path, config={"lr": 1}) as first:
        first.log({"loss": 2}, step=10)
    with ALAG("g", "e", root=tmp_path, resume=True) as second:
        second.log({"loss": 1})
    assert second.path == first.path
    assert [r["step"] for r in rows(second)] == ["10", "11"]
    assert json.load(open(os.path.join(second.path, "config.json"))) == {"lr": 1}
    sessions = json.load(open(os.path.join(second.path, "run.json")))["sessions"]
    assert [s["kind"] for s in sessions] == ["start", "resume"]


def test_resume_starts_a_run_that_doesnt_exist(tmp_path):
    with ALAG("g", "e", root=tmp_path, resume=True) as logger:
        pass
    assert logger.experiment == "e"


def test_attach_adds_scores_to_an_existing_run(tmp_path):
    with ALAG("g", "e", root=tmp_path) as train:
        train.log({"loss": 1}, step=500)
    with ALAG.attach(tmp_path / "g" / "e") as evaluate:
        evaluate.log({"test/acc": 0.9})
    assert rows(evaluate)[-1]["metric"] == "test/acc"
    assert rows(evaluate)[-1]["step"] == "501"
    with pytest.raises(FileNotFoundError):
        ALAG.attach(tmp_path / "g" / "missing")


def test_attaching_to_a_live_run_leaves_its_status_alone(tmp_path):
    train = ALAG("g", "e", root=tmp_path)
    with ALAG.attach(train.path) as evaluate:
        evaluate.log({"test/acc": 0.9})
    assert status(train)["state"] == "running"
    train.close()
    assert status(train)["state"] == "finished"


# ---------- run record ----------


def test_run_record_describes_the_process(tmp_path):
    import sys

    with ALAG("g", "e", root=tmp_path) as logger:
        pass
    session = json.load(open(os.path.join(logger.path, "run.json")))["sessions"][0]
    assert session["command"][0] == sys.executable
    assert session["outcome"] == "finished" and session["ended"] >= session["started"]
    assert session["python"] and session["host"] and "pytest" in session["packages"]


def test_git_state_saves_uncommitted_changes(tmp_path, monkeypatch):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    git = lambda *args: subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    git("init")
    (repo / "train.py").write_text("lr = 1\n")
    git("add", "train.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "x")
    (repo / "train.py").write_text("lr = 2\n")
    (repo / "new.py").write_text("")
    monkeypatch.setattr("sys.argv", [str(repo / "train.py")])
    from alag import _record

    state = _record.git_state(str(tmp_path / "git-1.diff"))
    assert len(state["commit"]) == 40 and state["dirty"]
    patch = (tmp_path / "git-1.diff").read_text()
    assert "# untracked: new.py" in patch and "+lr = 2" in patch


def test_record_can_be_turned_off(tmp_path):
    with ALAG("g", "e", root=tmp_path, record=False) as logger:
        pass
    assert not os.path.exists(os.path.join(logger.path, "run.json"))


# ---------- samples, events, goals ----------


def lines(logger, name):
    with open(os.path.join(logger.path, name)) as f:
        return [json.loads(line) for line in f]


def test_samples_mark_the_first_wrong_line(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log_sample("trace", "2+2", "a\nb\nX", expected="a\nb\nc", step=3)
        logger.log_sample("trace", "q", "abc", wrong=[(0, 1), 2], case="case-1")
        logger.log_sample("trace", "q", "same", expected="same")
    first, second, third = lines(logger, "samples.jsonl")
    assert first["wrong"] == [{"line": 3}] and first["case"] == "2+2" and first["step"] == 3
    assert second["wrong"] == [{"span": [0, 1]}, {"line": 2}] and second["case"] == "case-1"
    assert third["wrong"] == []


def test_short_output_is_wrong_where_it_ends():
    assert logger_module._first_wrong_line("a", "a\nb") == 2
    with pytest.raises(TypeError):
        logger_module._wrong_marks("line 3")


def test_events_text_and_checkpoints(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"x" * 1024)
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log({"loss": 1}, step=5)
        logger.event("raise dial", level=3)
        logger.text("batch short")
        logger.checkpoint(weights, val_loss=0.4)
    events = lines(logger, "events.jsonl")
    assert [(e["kind"], e["name"]) for e in events] == [
        ("event", "start"), ("event", "raise dial"), ("text", "batch short"),
        ("checkpoint", "model.pt"), ("event", "finish"),
    ]
    assert events[1] == {**events[1], "step": 5, "details": {"level": 3}}
    assert events[3]["details"]["val_loss"] == 0.4 and events[3]["details"]["size_mb"] == 0.0


def test_goal_is_saved_for_the_group(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.goal("bleu", "max")
        with pytest.raises(ValueError):
            logger.goal("bleu", "up")
    assert json.load(open(tmp_path / "g" / "layout.json")) == {"goals": {"bleu": "max"}}


# ---------- 0.3.0 ----------


class FakeTensor:
    """Enough of a torch tensor for log(): detach, numel, device, clone, float."""

    def __init__(self, value, device="cuda", size=1):
        self.value, self.size = value, size
        self.device = type("Device", (), {"type": device})()
        self.clones = 0

    def detach(self):
        return self

    def numel(self):
        return self.size

    def clone(self):
        self.clones += 1
        return FakeTensor(self.value, self.device.type, self.size)

    def __float__(self):
        if self.size != 1:
            raise ValueError("only one element tensors can be converted")
        return float(self.value)


def test_tensors_changed_in_place_after_log_keep_their_logged_value(tmp_path):
    cpu, gpu, big = FakeTensor(1.5, "cpu"), FakeTensor(2.5), FakeTensor(0.0, size=3)
    with pytest.warns(UserWarning, match="isn't a single number"):
        with ALAG("g", "e", root=tmp_path) as logger:
            logger.log({"cpu": cpu, "gpu": gpu, "big": big})
            cpu.value = gpu.value = 99.0  # like running.zero_() right after logging
    values = {r["metric"]: r["value"] for r in rows(logger)}
    assert values == {"cpu": "1.5", "gpu": "2.5"}
    assert gpu.clones == 1 and big.clones == 0


def test_registry_lists_each_logs_folder_once(tmp_path, monkeypatch):
    for _ in range(2):
        with ALAG("g", "e", root=tmp_path / "logs"):
            pass
    with open(logger_module._registry_file()) as f:
        assert f.read().splitlines() == [str((tmp_path / "logs").resolve())]
    monkeypatch.setenv("ALAG_NO_REGISTRY", "1")
    with ALAG("g", "e", root=tmp_path / "other"):
        pass
    with open(logger_module._registry_file()) as f:
        assert len(f.read().splitlines()) == 1


def test_archive_and_unarchive_keep_tags_and_notes(tmp_path):
    import alag

    with ALAG("sweep", "lr-1", root=tmp_path, tags=["x"], note="keep me") as one:
        one.archive()
    meta = json.load(open(os.path.join(one.path, "meta.json")))
    assert meta["archived"] and meta["tags"] == ["x"] and meta["note"] == "keep me"
    one_path = one.path
    with ALAG("sweep", "lr-2", root=tmp_path) as two, ALAG("other", "x", root=tmp_path):
        pass
    old = time.time() - 120
    for path in (one_path, two.path):
        os.utime(os.path.join(path, "metrics.csv"), (old, old))

    assert alag.unarchive(str(tmp_path / "sweep" / "lr-*")) == [one_path]
    assert sorted(alag.archive(tmp_path / "sweep")) == sorted([one_path, two.path])
    assert alag.archive(tmp_path / "sweep") == [], "already archived"
    assert alag.unarchive(tmp_path) == [one_path, two.path]
    assert "archived" not in json.load(open(os.path.join(one_path, "meta.json")))


def test_archive_skips_runs_still_logging(tmp_path):
    import alag

    with ALAG("g", "live", root=tmp_path) as logger:
        with pytest.warns(UserWarning, match="still running"):
            assert alag.archive(logger.path) == []
        assert alag.archive(logger.path, include_live=True) == [logger.path]


def test_layout_methods_keep_each_other(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.pin("val/loss")
        logger.section("validation", "val/loss")
        logger.pin_section("validation", "validation")
        logger.hide("system/cpu_percent")
        logger.overlay("loss", "train/loss", "val/loss")
        logger.overlay("loss", "train/loss", "val/loss", normalize=True)  # replaces
        logger.view("paper", "loss", "val/acc")
        with pytest.raises(ValueError):
            logger.overlay("solo", "x")
        with pytest.raises(ValueError):
            logger.view("empty")
    layout = json.load(open(tmp_path / "g" / "layout.json"))
    assert layout["pinned"] == ["val/loss"]
    assert layout["sections"] == {"val/loss": "validation"}
    assert layout["pinned_sections"] == ["validation"]
    assert layout["hidden"] == ["system/cpu_percent"]
    assert layout["overlays"] == [{"name": "loss", "metrics": ["train/loss", "val/loss"], "normalize": True}]
    assert layout["views"] == [{"name": "paper", "charts": ["loss", "val/acc"]}]


def test_status_and_record_hold_peak_ram(tmp_path):
    with ALAG("g", "e", root=tmp_path) as logger:
        status = json.load(open(os.path.join(logger.path, "status.json")))
    if logger_module._peak_ram_gb() is None:
        pytest.skip("peak memory isn't readable here")
    assert 0 < status["peak_ram_gb"] < status["ram_total_gb"]
    session = json.load(open(os.path.join(logger.path, "run.json")))["sessions"][0]
    assert session["peak_ram_gb"] > 0 and session["ram_total_gb"] > 0


def test_tree_ram_counts_child_processes(tmp_path):
    psutil = pytest.importorskip("psutil")
    import subprocess
    import sys

    process = psutil.Process()
    alone = logger_module._tree_ram_gb(psutil, process)
    # Random bytes, because macOS compresses memory and repeated bytes take almost none.
    child = subprocess.Popen([sys.executable, "-c", "import os, time; b = os.urandom(200 * 2**20); time.sleep(30)"])
    try:
        deadline = time.time() + 20
        while time.time() < deadline:
            with_child = logger_module._tree_ram_gb(psutil, process)
            if with_child - alone > 0.15:
                break
            time.sleep(0.2)
        assert with_child - alone > 0.15, (alone, with_child)
    finally:
        child.kill()
        child.wait()
