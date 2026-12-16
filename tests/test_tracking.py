"""Ranks, histograms, array images, SummaryWriter, load and the framework integrations."""

import json
import os
import sys
import types
import warnings

import pytest

from alag import ALAG, SummaryWriter, load


def lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def test_only_rank_zero_logs(tmp_path, monkeypatch, capsys):
    from alag import logger as logger_module

    for name in ("RANK", "WORLD_SIZE", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(logger_module, "_told_quiet", False)
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    quiet = ALAG("g", "e", root=tmp_path)
    quiet.log({"loss": 1.0})
    quiet.log_histogram("w", [1, 2, 3])
    quiet.close()
    with quiet:
        pass
    assert quiet.path is None and quiet.rank == 2
    assert not (tmp_path / "g").exists()
    ALAG("g", "e", root=tmp_path)
    told = capsys.readouterr().err
    assert told.count("not logging on rank 2 of 4") == 1, told   # said once, not silent

    with ALAG("g", "e", root=tmp_path, all_ranks=True) as every:
        every.log({"loss": 1.0})
    assert every.experiment == "e-rank2"

    monkeypatch.setenv("RANK", "0")
    with ALAG("g", "e", root=tmp_path) as zero:
        pass
    assert zero.experiment == "e" and zero.rank == 0


@pytest.mark.parametrize("variables", [
    {"SLURM_PROCID": "3"},                # srun -n 4 starting four independent runs
    {"OMPI_COMM_WORLD_RANK": "1"},        # the same with mpirun
    {"PMI_RANK": "1"},
    {"RANK": "2"},                        # no WORLD_SIZE, so not a training job's rank
    {"RANK": "2", "WORLD_SIZE": "1"},
    {"RANK": "x", "WORLD_SIZE": "4"},
])
def test_task_numbers_alone_dont_stop_logging(tmp_path, monkeypatch, variables):
    for name in ("RANK", "WORLD_SIZE", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK"):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log({"loss": 1.0})
    assert logger.path is not None and logger.rank == 0
    assert "loss" in open(os.path.join(logger.path, "metrics.csv")).read()


def test_rank_from_torch_distributed(tmp_path, monkeypatch, capsys):
    # A launcher that sets no environment variables, such as srun with init_process_group.
    from alag import logger as logger_module

    for name in ("RANK", "WORLD_SIZE", "SLURM_PROCID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(logger_module, "_told_quiet", False)
    fake = types.SimpleNamespace(is_available=lambda: True, is_initialized=lambda: True,
                                 get_rank=lambda: 1, get_world_size=lambda: 2)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake)
    quiet = ALAG("g", "e", root=tmp_path)
    assert quiet.path is None and quiet.rank == 1
    assert "rank 1 of 2" in capsys.readouterr().err
    fake.get_rank = lambda: 0
    with ALAG("g", "e", root=tmp_path) as zero:
        pass
    assert zero.path is not None


def test_histograms_from_lists_numpy_and_torch(tmp_path):
    np = pytest.importorskip("numpy")
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log_histogram("list", [[1, 2], [3, float("nan")]], step=1, bins=4)
        logger.log_histogram("numpy", np.arange(100.0), step=2, bins=10)
        logger.log_histogram("same", [5, 5, 5], step=3)
        logger.log_histogram("empty", [], step=4)
        torch = sys.modules.get("torch")
        if torch is not None:
            logger.log_histogram("torch", torch.arange(100.0), step=5, bins=10)
    got = {r["name"]: r for r in lines(os.path.join(logger.path, "histograms.jsonl"))}
    assert got["list"]["counts"] == [1, 0, 1, 1] and got["list"]["nonfinite"] == 1
    assert got["numpy"]["counts"] == [10] * 10 and got["numpy"]["min"] == 0 and got["numpy"]["max"] == 99
    assert got["same"]["counts"] == [3] and got["same"]["min"] == got["same"]["max"] == 5
    assert got["empty"]["count"] == 0
    if "torch" in got:
        assert got["torch"]["counts"] == [10] * 10 and got["torch"]["step"] == 5


def test_watch_logs_gradients_weights_and_norm(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.watch(model, every=2, log="all")
        for step in range(4):
            loss = model(torch.ones(4, 3)).pow(2).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            logger.log({"loss": loss}, step=step)
        model.eval()
        model(torch.ones(1, 3))  # evaluation passes aren't counted
    names = {(r["name"], r["step"]) for r in lines(os.path.join(logger.path, "histograms.jsonl"))}
    assert ("gradients/weight", 0) in names and ("parameters/bias", 2) in names
    assert not any(step in (1, 3) for _, step in names)
    with open(os.path.join(logger.path, "metrics.csv")) as f:
        norms = [line.split(",")[0] for line in f if "gradients/total_norm" in line]
    assert norms == ["0", "2"]


def test_watch_counts_backward_passes_only(tmp_path):
    torch = pytest.importorskip("torch")

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(3, 1)

        def forward(self, x):
            return self.layer(x)

    model = Net()
    x = torch.ones(2, 3)
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.watch(model, every=2)
        for step in range(4):
            with torch.no_grad():
                model(x)                         # a no-grad pass in training mode, such as for a target
            model(x).sum()                       # a pass that never reaches backward
            model.layer(x).pow(2).mean().backward()   # training calls a submodule, not model(...)
            model.zero_grad()
            logger.log({"loss": 1.0}, step=step)
    got = lines(os.path.join(logger.path, "histograms.jsonl"))
    assert sorted({r["step"] for r in got}) == [0, 2]
    assert {r["name"] for r in got} == {"gradients/layer.weight", "gradients/layer.bias"}
    with open(os.path.join(logger.path, "metrics.csv")) as f:
        norms = [line.strip().split(",") for line in f if "gradients/total_norm" in line]
    assert [n[0] for n in norms] == ["0", "2"]
    assert all(float(n[3]) > 0 for n in norms)


def test_images_from_arrays(tmp_path):
    np = pytest.importorskip("numpy")
    with ALAG("g", "e", root=tmp_path) as logger:
        logger.log_image("chw", np.ones((3, 4, 5)), step=0)
        logger.log_image("grey", np.zeros((4, 5), dtype=np.uint8), step=0)
    for name in ("chw", "grey"):
        data = open(os.path.join(logger.path, "images", name, "0.png"), "rb").read()
        assert data.startswith(b"\x89PNG")
    pil = pytest.importorskip("PIL.Image")
    image = pil.open(os.path.join(logger.path, "images", "chw", "0.png"))
    assert image.size == (5, 4) and image.getpixel((0, 0)) == (255, 255, 255)


def test_summary_writer_takes_tensorboard_calls(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.chdir(tmp_path)
    with SummaryWriter("runs/sweep/lr-0.1", config={"lr": 0.1}) as writer:
        for step in range(3):
            writer.add_scalar("loss", 1.0 / (step + 1), step)
            writer.add_scalars("acc", {"train": 0.5, "val": 0.4}, step)
        writer.add_histogram("w", np.arange(10.0), 2)
        writer.add_image("img", np.ones((3, 2, 2)), 2)
        writer.add_images("batch", np.ones((3, 3, 2, 2)), 2)
        writer.add_text("note", "hello", 2)
        writer.add_hparams({"batch": 32}, {"hparam/acc": 0.9})
        writer.add_custom_scalars({"cat": {"both": ["Multiline", ["loss", "acc/train"]]}})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            writer.add_audio("a", None)
            writer.add_audio("a", None)
        assert len(caught) == 1
    run = tmp_path / "runs" / "sweep" / "lr-0.1"
    assert json.load(open(run / "config.json")) == {"lr": 0.1, "batch": 32}
    layout = json.load(open(tmp_path / "runs" / "sweep" / "layout.json"))
    assert {o["name"] for o in layout["overlays"]} == {"acc", "both"}
    events = lines(run / "events.jsonl")
    assert any(e["name"] == "note: hello" and e["step"] == 2 for e in events)
    assert (run / "images" / "batch" / "2.png").is_file()
    frame = load(tmp_path / "runs")
    assert list(frame["step"]) == [0, 1, 2]
    assert list(frame["loss"]) == [1.0, 0.5, 1 / 3]
    assert frame["hparam/acc"].iloc[-1] == 0.9 and frame["config/lr"].iloc[0] == 0.1
    assert set(frame["run"]) == {"lr-0.1"} and set(frame["group"]) == {"sweep"}


def test_load_reads_groups_and_skips_archived(tmp_path):
    pytest.importorskip("pandas")
    for name, lr in (("a", 0.1), ("b", 0.2)):
        with ALAG("g", name, root=tmp_path, config={"opt": {"lr": lr}}) as logger:
            logger.log({"loss": lr, "acc": 1}, step=0)
            logger.log({"loss": lr / 2}, step=5)
    ALAG.attach(tmp_path / "g" / "b").close()
    from alag import archive

    archive(tmp_path / "g" / "b")
    frame = load(tmp_path)
    assert list(frame["run"]) == ["a", "a"]
    assert frame["acc"].isna().tolist() == [False, True]
    assert frame["config/opt/lr"].tolist() == [0.1, 0.1]
    assert len(load(tmp_path / "g", include_archived=True)) == 4
    assert load(tmp_path / "missing").empty


def test_lightning_logger(tmp_path):
    pytest.importorskip("lightning")
    torch = pytest.importorskip("torch")
    import lightning.pytorch as pl

    from alag.lightning import ALAGLogger

    class Model(pl.LightningModule):
        def __init__(self, lr=0.1):
            super().__init__()
            self.save_hyperparameters()
            self.layer = torch.nn.Linear(2, 1)

        def training_step(self, batch, _):
            loss = self.layer(batch[0]).pow(2).mean()
            self.log("train/loss", loss)
            return loss

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=self.hparams.lr)

    data = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.ones(8, 2)), batch_size=2)
    logger = ALAGLogger("g", "e", root=tmp_path)
    trainer = pl.Trainer(max_epochs=2, logger=logger, log_every_n_steps=1, enable_checkpointing=False,
                         enable_progress_bar=False, enable_model_summary=False, accelerator="cpu")
    trainer.fit(Model(), data)
    run = tmp_path / "g" / "e"
    assert json.load(open(run / "config.json"))["lr"] == 0.1
    assert "train/loss" in open(run / "metrics.csv").read()
    assert json.load(open(run / "status.json"))["state"] == "finished"


def test_huggingface_callback(tmp_path):
    pytest.importorskip("transformers")
    from transformers import TrainerControl, TrainerState, TrainingArguments

    from alag.huggingface import ALAGCallback

    args = TrainingArguments(output_dir=str(tmp_path / "out" / "my-model"), report_to="none", learning_rate=3e-4)
    state = TrainerState(max_steps=10, is_world_process_zero=True)
    callback = ALAGCallback(root=tmp_path)
    callback.on_train_begin(args, state, TrainerControl())
    state.global_step = 5
    callback.on_log(args, state, TrainerControl(), logs={"loss": 0.5, "eval_loss": 0.6, "epoch": 1.0, "note": "x"})
    callback.on_train_end(args, state, TrainerControl())
    run = callback.logger.path
    assert os.path.basename(os.path.dirname(run)) == "my-model"
    assert json.load(open(os.path.join(run, "config.json")))["learning_rate"] == 3e-4
    metrics = open(os.path.join(run, "metrics.csv")).read()
    assert "5," in metrics and "train/loss" in metrics and "eval/loss" in metrics and "note" not in metrics


def test_keras_callback(tmp_path, monkeypatch):
    # Keras isn't needed: the callback only subclasses keras.callbacks.Callback.
    fake = types.ModuleType("keras")
    fake.callbacks = types.SimpleNamespace(Callback=type("Callback", (), {"__init__": lambda self: None}))
    monkeypatch.setitem(sys.modules, "keras", fake)
    monkeypatch.delitem(sys.modules, "alag.keras", raising=False)
    from alag.keras import ALAGCallback

    callback = ALAGCallback("g", "e", root=tmp_path, log_every=2)
    callback.params = {"epochs": 2, "steps": 4}
    callback.on_train_begin()
    for epoch in range(2):
        for batch in range(4):
            callback.on_train_batch_end(batch, {"loss": 1.0})
        callback.on_epoch_end(epoch, {"loss": 0.9, "val_loss": 1.1})
    callback.on_train_end()
    with open(os.path.join(callback.logger.path, "metrics.csv")) as f:
        rows = [line.strip().split(",") for line in f][1:]
    assert [r[0] for r in rows if r[2] == "val/loss"] == ["4", "8"]
    assert [r[0] for r in rows if r[2] == "train/loss"] == ["2", "4", "4", "6", "8", "8"]
    assert json.load(open(os.path.join(callback.logger.path, "status.json")))["total_steps"] == 8


def test_show_starts_the_viewer_once(tmp_path, monkeypatch):
    pytest.importorskip("IPython")
    import shutil
    import urllib.request

    from alag import logger as logger_module

    if not os.environ.get("ALAG_BINARY") and not shutil.which("alag"):
        pytest.skip("the alag command isn't installed")
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    monkeypatch.setattr(logger_module, "_servers", {})
    try:
        logger_module.show(tmp_path, port=6190)
        logger_module.show(tmp_path, port=6190)
        (process, port), = logger_module._servers.values()
        assert len(shown) == 2 and f"localhost:{port}" in shown[0].src
        assert urllib.request.urlopen(f"http://localhost:{port}/api/tree").status == 200
    finally:
        for process, _ in logger_module._servers.values():
            process.terminate()
