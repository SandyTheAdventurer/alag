# Logging

Create one `ALAG` per run. Everything it writes goes to `logs/<group>/<experiment>/`.

```python
from alag import ALAG

logger = ALAG(group="my-group", experiment="my-experiment", config={"lr": 3e-4})
```

If an experiment with that name already exists in the group, ALAG creates a new one with a number on the end, such as `my-experiment-2`, so a re-run never mixes with earlier results. `logger.experiment` holds the name it used.

## Adding to an existing run

To continue a run, such as after the job was preempted, pass `resume=True`. ALAG appends to the same folder, and steps continue from the last one logged:

```python
logger = ALAG("my-group", "my-experiment", resume=True)
```

If the run doesn't exist yet, it's created, so the same line works for the first start and every restart.

To add results from a separate script, such as test scores from an evaluation, attach to the run's folder:

```python
with ALAG.attach("logs/my-group/my-experiment") as logger:
    logger.log({"test/acc": 0.91, "test/loss": 0.31})
```

Each start, resume and attach is a session in the run's record, so you can see what evaluated what. A script attached to a run that's still training adds its values without touching the run's status.

## Scalars

```python
logger.log({"train/loss": loss, "train/acc": acc}, step=step)
```

Values can be Python numbers or 0-d tensors, including GPU tensors. Leave out `step` and ALAG counts up from the last step you used.

Values that aren't numbers are skipped. `nan` and `inf` are kept, and show as gaps in the chart.

The part of a name before the first slash picks the chart's section in the viewer, so `train/loss` goes under `train`.

Every run gets a [status](watching.md), so the viewer and `alag watch` can tell whether it's running, stalled, finished or failed. Pass `total_steps` to get an ETA.

## Images

```python
logger.log_image("confusion-matrix", "confusion.png", step=step)  # from a file
logger.log_image("loss-curve", fig, step=step)                    # from a matplotlib figure
logger.log_image("inputs", batch[0], step=step)                   # from a tensor or numpy array
```

Arrays and tensors can be `HWC` (height, width, channels) or `CHW`, guessed from the shape unless you pass `dataformats="CHW"`; a 2-D array is greyscale. Floats are read as 0 to 1, as in TensorBoard. PIL images work too.

The viewer shows each image name with a slider to move between steps. Names can contain slashes, such as `val/samples`.

## Histograms

```python
logger.log_histogram("weights/layer1", model.layer1.weight, step=step)
```

A histogram logs the spread of many values at once: weights, gradients, activations or per-example losses. `values` can be a tensor, a numpy array or a list. Its chart shows the median over steps, with bands for the middle 68% and 96% of the values, like TensorBoard's Distributions. With more than three runs on one chart only the medians are drawn, and the tooltip gives each run's range.

To log a whole model, call `watch` once before training:

```python
logger.watch(model, every=100)                # gradients
logger.watch(model, every=100, log="all")     # gradients and weights
```

Every 100 training passes this logs a histogram of each parameter's gradient as `gradients/<name>`, and the total gradient norm as `gradients/total_norm`. With `log="parameters"` or `"all"` it logs the weights as `parameters/<name>`. A pass is a backward pass through the model in training mode. Forward passes under `torch.no_grad()`, ones that never reach `backward()`, and evaluation don't count, and it works however the model is called, including submodules called directly. Gradients are caught as backward computes them, so `zero_grad` doesn't hide them.

Histograms wait for the GPU, so log them every so often, not on every step. Between logged passes, `watch` costs about 2 µs per parameter tensor per backward pass, which is PyTorch's cost of calling a Python hook: 0.3 ms for ResNet-50's 161 tensors. On a GPU this usually overlaps with the GPU's own work.

## Hyperparameters

The `config` you pass to `ALAG` is saved as `config.json` and shown in the viewer's **Hyperparameters** tab. Nested dictionaries are fine. Values that JSON can't store are saved as text. To add settings once the run has started, use `logger.add_config({"batch_size": 64})`.

## Several GPUs

In distributed training, such as `torchrun` on several GPUs, only rank 0 logs, and `ALAG(...)` does nothing on the other ranks, saying so once. Independent runs started together, such as with `srun -n 4`, all log. See [Several GPUs](integrations.md#several-gpus).

## How the run was made

When a run starts, ALAG records how it was started, in `run.json`:

- the command line and working directory
- the git commit and branch of the script's folder; uncommitted changes, including new files, are saved to `git-1.diff` beside it
- the machine, operating system, GPUs and `CUDA_VISIBLE_DEVICES`
- the Python version and the versions of the libraries the program imported, such as torch and numpy
- when it ended and how: finished, or failed with the traceback

The viewer's **Run** tab compares these across runs and highlights what differs, so a different command line, commit or batch-size default stands out. Pass `record=False` to turn it off.

## Text samples

For models that write text, save samples with the wrong part marked:

```python
logger.log_sample("trace", input=question, output=model_answer, expected=reference)
```

With `expected`, ALAG marks the first line where the output differs. To mark it yourself, pass `wrong=`: a line number counting from 1, a `(start, end)` character range in the output, or a list of these. `case=` names the example, so the viewer can show the same one across runs; it defaults to the input.

The **Samples** tab lists the cases, shows each run's output side by side with the wrong part highlighted, and counts where each run first goes wrong.

## Events

Record things that happen, with optional details:

```python
logger.event("raise dial", level=3)
logger.text("batch short: 112 of 128")
logger.checkpoint("checkpoints/step-4000.pt", val_loss=0.41)
```

Events and checkpoints show as markers on the charts, and everything, including text lines, is listed in the **Events** tab with its time and step. Starting, resuming, finishing and failing are recorded as events too.

## Files

`logger.save_file` copies any file into the run, such as a config, a plot or the predictions:

```python
logger.save_file("predictions.csv")
logger.save_file("out/report.html", name="eval/report.html")
```

Files are kept in the run's `files/` folder and can be downloaded from the **Run** tab. Saving the same name again replaces it. The copy is made on the spot, so for a big checkpoint use `logger.checkpoint`, which only records where the file is.

## Console output

What your script prints is saved in the run's `console.log`, including the traceback if it crashes, and shown in the **Run** tab. Progress bars are saved as they end up, not once per redraw. Pass `console=False` to turn this off.

It covers everything Python writes to `sys.stdout` and `sys.stderr` from when the logger is made until it closes. Output from C libraries and other programs you start isn't included. At most 20 MB is saved each time the run is started or resumed.

!!! warning
    If your script prints a password or a token, it's in `console.log` too, and in [exports and share links](sharing.md).

## Tags and notes

```python
logger.tag("baseline", "ablation")
logger.note("Loss spikes after the LR warmup ends")
```

You can also pass `tags=[...]` and `note="..."` to `ALAG`, or edit both later in the viewer.

## Flags

A flag sets a target for the whole group: a metric should cross a value by a step.

```python
logger.flag("val/loss", below=0.5, by_step=1000)
logger.flag("val/acc", above=0.9, by_step=2000)
```

The viewer draws the target on the chart and says which experiments reached it, missed it, or haven't got there yet.

## Arranging charts

```python
logger.section("validation", "val/loss", "bleu")       # show these under one heading
logger.pin("val/loss")                                  # keep this at the top
logger.pin_section("validation")                        # keep this whole section at the top
logger.hide("system/cpu_percent")                       # move this out of the way
logger.overlay("loss", "train/loss", "val/loss")        # draw these on one chart
logger.overlay("scales", "lr", "grad_norm", normalize=True)
logger.view("paper", "val/loss", "val/acc", "loss")    # a saved view of these charts
```

These apply to the whole group, so they stay in place when you compare its experiments. You can also change them in the viewer.

## Archiving

```python
logger.archive()                          # hide this run in the viewer, alag status and exports
alag.archive("logs/sweep/lr-*")           # several runs, by folder or pattern
alag.unarchive("logs/sweep/lr-1e-3")
```

Nothing is moved or deleted: archiving sets a flag in the run's `meta.json`. `alag.archive` skips runs that are still running unless you pass `include_live=True`.

## System metrics

These are off by default. To turn them on, install the extra and pass `system_metrics=True`:

```sh
pip install 'alag[system]'
```

```python
logger = ALAG(group="my-group", experiment="my-experiment", system_metrics=True)
```

Every 10 seconds, a background thread logs CPU use, system RAM, how full the disk holding the logs is (`system/disk_used_percent`), how fast the machine reads and writes its disks (`system/disk_read_mb_s`, `system/disk_write_mb_s`), your process's RAM (`system/process_ram_gb`), and the RAM of your process together with its child processes, such as DataLoader workers (`system/process_tree_ram_gb`). On Linux, memory the processes share is counted once. If `nvidia-smi` is available, it also logs utilization, memory, temperature and power for each GPU. GPU memory is the total in use on that card, including other programs.

Whether or not system metrics are on, the run's highest RAM use is saved in `status.json` and the run record when it ends. A run that's killed after coming close to the machine's RAM is described as "likely out of memory".

Each sample uses your latest training step. Before your first `logger.log`, or during a long step, several samples share a step, so set **X axis** to **Elapsed time** to read these charts.

## Speed

`logger.log` is built to stay out of your training loop. It only puts the values on an in-memory queue and returns. A background thread formats them and writes to disk about once a second.

You can pass GPU tensors straight to `logger.log`. The background thread reads them, so your training loop doesn't wait for the GPU the way it does with `loss.item()`. A one-element GPU tensor is copied first, without waiting, and a CPU one is read on the spot, so changing the tensor in place right after logging it can't change the logged value.

On an RTX 3050 laptop GPU, a `logger.log` call with a GPU tensor took about 15 µs. A 6 ms training step was no slower with logging than without it, with or without system metrics. Any difference was smaller than the variation between runs.

`logger.log_image` does its work immediately, because matplotlib isn't thread-safe. Log images occasionally, not on every step.

## When something goes wrong

Logging never stops your training. If a value can't be turned into a number, such as `None` or a 2-element tensor, it's skipped with a warning the first time it happens for that metric. If writing fails, such as on a full disk, values are kept in memory and written once it works again; the run's status shows the error meanwhile.

If a group's `flags.json` or `layout.json` isn't valid JSON, such as after a hand edit, it's kept as `layout.json.corrupt-<time>` instead of being replaced, with a warning.

## Finishing a run

Queued values are written when your program exits, including after an exception, which marks the run as failed. If the process is killed outright, you can lose about the last second of values. Calling `log()` after `close()` raises an error.

To finish earlier, call `logger.close()`, or use a `with` block:

```python
with ALAG(group="my-group", experiment="my-experiment") as logger:
    ...
```
