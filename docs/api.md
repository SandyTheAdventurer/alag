# Python API

```python
from alag import ALAG
```

## `ALAG(group, experiment, config=None, root="logs", tags=None, note=None, system_metrics=False, resume=False, total_steps=None, stall_after=None, record=True, all_ranks=False, console=True, notify=None)`

Starts logging one run to `<root>/<group>/<experiment>/`.

| Argument | Meaning |
|---|---|
| `group` | Folder that groups related runs. Flags, sections and pins are shared by a group. |
| `experiment` | Name of this run. If it's taken, `-2`, `-3`… is added. |
| `config` | Hyperparameters to save, as a dictionary. |
| `root` | Folder that holds every group. |
| `tags` | List of tags to add. |
| `note` | Note to set. |
| `system_metrics` | Log CPU, RAM, disk and GPU use every 10 seconds. Needs `pip install 'alag[system]'`. |
| `resume` | Add to the experiment if it exists, instead of making `-2`. |
| `total_steps` | The last step, for an ETA. |
| `stall_after` | Seconds without `log()` before the run counts as stalled. |
| `record` | Save how the run was made in `run.json`. |
| `all_ranks` | In distributed training, log from every process, not only rank 0. Ranks after 0 log to `<experiment>-rank<N>`. |
| `console` | Save what the script prints in `console.log`. |
| `notify` | Where to send a message when the run ends or needs attention: a web address, or a function taking `(title, message)`. See [Messages](watching.md#messages-from-the-run-itself). |

`group` and `experiment` can't be empty, `.` or `..`, or contain slashes.

Attributes: `logger.path` is the run's folder, `logger.experiment` is the name actually used, and `logger.rank` is the process's rank. On ranks after 0 of a distributed job, `ALAG(...)` gives a logger whose calls do nothing and prints one line saying so; its `logger.path` is `None`. See [Several GPUs](integrations.md#several-gpus) for what counts as distributed.

## Methods

| Method | What it does |
|---|---|
| `log(metrics, step=None)` | Queue a dictionary of scalars. Without `step`, counts up from the last step. |
| `log_image(name, image, step=None, dataformats=None)` | Save an image from a file path, a matplotlib figure, a PIL image, or an array or tensor (`HWC`, `CHW` or `HW`). Without `step`, uses the last logged step. |
| `log_histogram(name, values, step=None, bins=64)` | Log the spread of a tensor, array or list, drawn as a median with bands. |
| `watch(model, every=100, log="gradients")` | Log histograms of a PyTorch model's gradients (`"gradients"`), weights (`"parameters"`) or both (`"all"`) every `every` training passes, plus the total gradient norm. |
| `log_sample(kind, input, output, expected=None, wrong=None, case=None, step=None)` | Save a text sample with its wrong part marked. |
| `event(name, step=None, **details)` | Record an event, shown as a marker on the charts. |
| `text(message, step=None)` | Record a line of text. |
| `checkpoint(path, step=None, **metrics)` | Record a saved checkpoint, with optional scores. |
| `save_file(path, name=None)` | Copy a file into the run, under its own name or `name`. Returns the copy's path. |
| `notify(message)` | Send a message to the `notify=` address. Does nothing without one. |
| `progress(total_steps)` | Set the last step, for an ETA. |
| `add_config(values)` | Add settings to the run's config. |
| `goal(metric, direction)` | Say whether `"min"` or `"max"` is best, for the results table. |
| `tag(*tags)` | Add tags. |
| `note(text)` | Set the note, replacing any earlier one. |
| `flag(metric, by_step, below=None, above=None)` | Set a target for the group. Pass exactly one of `below` or `above`. |
| `section(name, *metrics)` | Show these metrics' charts under one heading, for the group. |
| `pin(*names)` | Keep these charts or images at the top, for the group. |
| `pin_section(*names)` | Keep these sections at the top, for the group. |
| `hide(*names)` | Move these charts out of the way, for the group. |
| `overlay(name, *metrics, normalize=False)` | Draw these metrics on one chart called `name`, for the group. |
| `view(name, *charts)` | Save a view showing only these charts or overlays, in order, for the group. |
| `archive()` / `unarchive()` | Hide this run in the viewer, `alag status` and exports, or show it again. |
| `flush()` | Write everything queued so far to disk. |
| `close()` | Flush and stop. Runs automatically at exit. |

`ALAG` is also a context manager: a `with` block calls `close()` at the end, and an exception inside it marks the run as failed.

## `ALAG.attach(path, **kwargs)`

Opens an existing run's folder to add to it, such as `ALAG.attach("logs/my-group/my-run")`. Raises `FileNotFoundError` if there's no run there.

## `alag.archive(*paths, include_live=False)` and `alag.unarchive(*paths)`

Archive or unarchive runs by folder, group folder or pattern, such as `alag.archive("logs/sweep/lr-*")`. Runs still running are skipped unless `include_live=True`. Returns the run folders changed.

## `alag.load(path="logs", include_archived=False)`

Reads a run, a group or a whole logs folder into a pandas DataFrame, a row per run and step. See [Reading runs in code](integrations.md#reading-runs-in-code).

## `alag.best(path, metric, direction=None, include_failed=False, include_archived=False)`

The run with the best value of a metric in a run, a group or a whole logs folder. Returns an object with `path`, `metric`, `value`, `step`, `config`, and `checkpoint` and `checkpoint_step` for the checkpoint logged closest to that step (`None` if there are none). `direction` is `"min"` or `"max"`; without it, `logger.goal` or the metric's name decides. Raises `ValueError` if no run logged the metric. See [Finding the best run](integrations.md#finding-the-best-run).

## `alag.find(path, where, include_archived=False)`

The folders of the runs matching a [search](viewing.md#searching-by-value), such as `alag.find("logs/sweep", "val/acc > 0.9 and lr < 1e-3")`, newest first. Raises `ValueError` if the search can't be read.

## `alag.show(root="logs", port=6100, height=650)`

Shows the viewer in a notebook cell, starting the server once per folder. See [Notebooks](integrations.md#notebooks).

## `alag.SummaryWriter(log_dir=None, comment="", **kwargs)`

Takes the same calls as TensorBoard's `SummaryWriter`. See [Coming from TensorBoard](integrations.md#coming-from-tensorboard).

## Framework integrations

`alag.lightning.ALAGLogger(group, experiment=None, root="logs", **kwargs)`, `alag.huggingface.ALAGCallback(group=None, experiment=None, root="logs", **kwargs)` and `alag.keras.ALAGCallback(group, experiment="keras", root="logs", log_every=None, **kwargs)`. Extra keyword arguments go to `ALAG`. See [Frameworks and notebooks](integrations.md).

## `alag` command

```
Usage: alag [LOGDIR] [--port PORT] [--host ADDRESS] [--cache-mb MB]
       alag [LOGDIR] --export FILE [--include-archived] [--full]
       alag status [PATH...] [--json] [--live] [--all] [--everywhere] [--where SEARCH] [--remote LINK]
       alag show RUN [--json] [--curve METRIC] [--points N] [--remote LINK]
       alag watch RUN [--every MINUTES] [--exec COMMAND]
       alag check RUN --expect KINDS
       alag archive PATH... [--older-than AGE] [--dry-run] [--include-live]
       alag unarchive PATH...
```

See [Viewing](viewing.md), [Sharing](sharing.md), [Watching runs](watching.md) and [Scripts and agents](agents.md). `alag --help` lists every option.
