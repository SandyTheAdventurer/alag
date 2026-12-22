# Frameworks and notebooks

ALAG works with plain PyTorch through `ALAG(...)`, and plugs into the tools you may already train with.

## Coming from TensorBoard

Change one import:

```python
# from torch.utils.tensorboard import SummaryWriter
from alag import SummaryWriter

writer = SummaryWriter("runs/sweep/lr-0.1")
writer.add_scalar("train/loss", loss, step)
```

The rest of your code stays the same. The folder holding a run becomes its group: `runs/sweep/lr-0.1` is run `lr-0.1` in group `sweep`, viewed with `alag runs`. A two-part folder such as `runs/exp1` is run `exp1` in group `runs`, viewed with `alag .`.

| TensorBoard call | In ALAG |
|---|---|
| `add_scalar` | a metric |
| `add_scalars("acc", {"train": a, "val": b})` | metrics `acc/train` and `acc/val`, drawn together as an overlay called `acc` |
| `add_histogram` | a [histogram](logging.md#histograms) |
| `add_image`, `add_images`, `add_figure` | images; a batch becomes a grid of up to 8 across |
| `add_text` | a line in the run's Events tab, as `tag: text` |
| `add_hparams` | settings added to the run's config, and the results logged as metrics |
| `add_custom_scalars` | `Multiline` charts become overlays |
| `flush`, `close`, `with` | the same |

Audio, video, graphs, embeddings, meshes and PR curves are skipped, with one warning each. Extra keyword arguments go to `ALAG`, such as `SummaryWriter("runs/a/b", config={"lr": 0.1}, system_metrics=True)`.

## PyTorch Lightning

```python
from alag.lightning import ALAGLogger

trainer = Trainer(logger=ALAGLogger("my-group", "my-experiment"))
```

Everything you `self.log(...)` is logged, and `save_hyperparameters()` fills the run's config. `experiment` defaults to the start time. `trainer.logger.experiment` is the `ALAG` logger itself, for samples, images and events. A run that raises shows as failed.

## Hugging Face Trainer

```python
from alag.huggingface import ALAGCallback

args = TrainingArguments(output_dir="out/my-model", report_to="none")
trainer = Trainer(model=model, args=args, train_dataset=data, callbacks=[ALAGCallback()])
```

Metrics are renamed the way other trackers do it: `loss` becomes `train/loss` and `eval_loss` becomes `eval/loss`. The training arguments and the model's config become the run's config, `max_steps` gives the ETA, and each saved checkpoint is an event. The group defaults to the name of `output_dir` and the run to `run_name`; pass `ALAGCallback("group", "run")` to choose them. `report_to="none"` stops the Trainer from also logging to TensorBoard.

## Keras

```python
from alag.keras import ALAGCallback

model.fit(x, y, epochs=10, validation_data=(vx, vy), callbacks=[ALAGCallback("my-group", "my-experiment")])
```

Logs after every epoch: `loss` becomes `train/loss` and `val_loss` becomes `val/loss`, with the epoch as the step. Pass `log_every=50` to also log every 50 batches; steps are then batches.

## Several GPUs

In distributed training every process runs your script, but only rank 0 logs. On the other ranks `ALAG(...)` gives a logger whose calls do nothing, so you don't need `if rank == 0` around them. Each of those processes prints one line saying so, such as `alag: not logging on rank 3 of 8; rank 0 logs`.

A job counts as distributed when either of these is true:

- `RANK` and a `WORLD_SIZE` above 1 are set. `torchrun`, Accelerate, DeepSpeed and Kubernetes training jobs set them.
- `torch.distributed` is already set up when you create the logger.

SLURM and MPI task numbers on their own don't count, because they also number independent runs: a sweep started with `srun -n 4 python train.py` logs all four runs. If you start distributed training with `srun` or `mpirun` yourself, without `torchrun`, create the logger after `init_process_group`.

To log from every process, such as per-GPU memory, pass `all_ranks=True`. Rank 0 logs to the experiment's name and each other rank to `<experiment>-rank<N>`.

## Notebooks

```python
import alag

alag.show()          # the viewer for ./logs, inside the notebook
alag.show("runs")    # another folder
```

This starts the `alag` server once per folder and shows the viewer in the cell's output. It works in Jupyter, JupyterLab and VS Code on your own machine, and in Google Colab. Later calls show the same server again. It stops when the kernel does.

On a remote Jupyter server, the viewer runs on that server, so the browser can't reach it at `localhost`. Run `alag` in a terminal there and forward the port instead, as in [Viewing](viewing.md#from-another-computer).

## Reading runs in code

```python
import alag

df = alag.load("logs/my-group")
df.groupby("config/lr")["val/loss"].min()
```

`alag.load` reads a run, a group or a whole logs folder into a pandas DataFrame with a row per run and step. Columns are `group`, `run`, `step`, `time` (seconds since the run's first value), a column per metric, and a column per setting as `config/<name>`, with nested settings joined by `/`. Archived runs are left out unless you pass `include_archived=True`. It needs `pip install pandas`.

### Finding the best run

```python
best = alag.best("logs/my-group", "val/loss")
model.load_state_dict(torch.load(best.checkpoint))
print(best.path, best.value, best.step, best.config)
```

`alag.best` returns the run with the best value of a metric and the checkpoint logged closest to that step with `logger.checkpoint`. Whether lower or higher is better comes from `logger.goal` or the metric's name, or pass `"min"` or `"max"`. Runs that failed, were killed or hit NaN don't count unless you pass `include_failed=True`.

For more than one run, `alag.find("logs/my-group", "val/acc > 0.9 and lr < 1e-3")` returns the folders of those that match a [search](viewing.md#searching-by-value). Neither needs pandas.
