# Python API

```python
from alag import ALAG
```

## `ALAG(group, experiment, config=None, root="logs", tags=None, note=None, system_metrics=False, resume=False, total_steps=None, stall_after=None, record=True)`

Starts logging one run to `<root>/<group>/<experiment>/`.

| Argument | Meaning |
|---|---|
| `group` | Folder that groups related runs. Flags, sections and pins are shared by a group. |
| `experiment` | Name of this run. If it's taken, `-2`, `-3`… is added. |
| `config` | Hyperparameters to save, as a dictionary. |
| `root` | Folder that holds every group. |
| `tags` | List of tags to add. |
| `note` | Note to set. |
| `system_metrics` | Log CPU, RAM and GPU use every 10 seconds. Needs `pip install 'alag[system]'`. |
| `resume` | Add to the experiment if it exists, instead of making `-2`. |
| `total_steps` | The last step, for an ETA. |
| `stall_after` | Seconds without `log()` before the run counts as stalled. |
| `record` | Save how the run was made in `run.json`. |

`group` and `experiment` can't be empty, `.` or `..`, or contain slashes.

Attributes: `logger.path` is the run's folder, and `logger.experiment` is the name actually used.

## Methods

| Method | What it does |
|---|---|
| `log(metrics, step=None)` | Queue a dictionary of scalars. Without `step`, counts up from the last step. |
| `log_image(name, image, step=None)` | Save an image from a file path or a matplotlib figure. Without `step`, uses the last logged step. |
| `log_sample(kind, input, output, expected=None, wrong=None, case=None, step=None)` | Save a text sample with its wrong part marked. |
| `event(name, step=None, **details)` | Record an event, shown as a marker on the charts. |
| `text(message, step=None)` | Record a line of text. |
| `checkpoint(path, step=None, **metrics)` | Record a saved checkpoint, with optional scores. |
| `progress(total_steps)` | Set the last step, for an ETA. |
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

## `alag` command

```
Usage: alag [LOGDIR] [--port PORT] [--host ADDRESS] [--cache-mb MB]
       alag [LOGDIR] --export FILE [--include-archived] [--full]
       alag status [PATH...] [--json] [--live] [--all] [--everywhere] [--remote LINK]
       alag show RUN [--json] [--curve METRIC] [--points N] [--remote LINK]
       alag watch RUN [--every MINUTES] [--exec COMMAND]
       alag check RUN --expect KINDS
       alag archive PATH... [--older-than AGE] [--dry-run] [--include-live]
       alag unarchive PATH...
```

See [Viewing](viewing.md), [Sharing](sharing.md), [Watching runs](watching.md) and [Scripts and agents](agents.md). `alag --help` lists every option.
