# ALAG

**A** simple **L**ogging **A**nd **G**raphing tool, for researchers.

Docs and a live demo: https://sandytheadventurer.github.io/alag/

## Why

A researcher who wants to log a run and look at the results shouldn't have to:

- sign up for an account or set up a service first,
- run a heavy tracking server or database,
- fight the viewer to compare several runs side by side.

ALAG aims to do two things well, logging and graphing, without the overhead. Comparing multiple runs is a core feature.

## Install

```sh
pip install alag
```

This gives you the `ALAG` class for your training code and the `alag` command for viewing results.

Wheels are built for Linux (x86-64 and ARM, glibc 2.17 or newer), macOS (Intel and Apple Silicon) and Windows. On any other platform, pip builds ALAG from source, which needs [Rust](https://rustup.rs).

## Usage

Log from your training code:

```python
from alag import ALAG

logger = ALAG(group="my-group", experiment="my-experiment", config={"lr": 3e-4}, total_steps=10_000)

logger.log({"train/loss": 0.42}, step=100)
logger.log_sample("trace", question, answer, expected=reference)  # wrong line marked
logger.event("raise dial", level=3)                               # a marker on the charts
logger.checkpoint("checkpoints/step-100.pt", val_loss=0.41)
logger.log_image("confusion-matrix", "confusion.png", step=100)  # from a file
logger.log_image("loss-curve", fig, step=100)                    # from a matplotlib figure

logger.tag("baseline", "ablation")
logger.note("Loss spikes after the LR warmup ends")
logger.flag("val/loss", below=0.5, by_step=1000)
logger.section("validation", "val/loss", "bleu")
logger.pin("val/loss")
```

`ALAG` also takes `tags=[...]`, `note="..."`, `system_metrics=True`, `resume=True` and `stall_after=` directly. To add test scores to a finished run from another script, use `ALAG.attach("logs/my-group/my-experiment")`.

Then view your experiments:

```sh
alag                # serves ./logs at http://localhost:6100
alag path/to/logs --port 8000
alag --export report.html   # one HTML file to send to someone
alag --host 0.0.0.0         # read-only, for another computer on your network
alag watch logs/my-group/my-experiment   # wait until it finishes, fails, stalls or hits NaN
```

If an experiment with that name already exists in the group, ALAG creates a new one with a number on the end, such as `my-experiment-2`, so a re-run never mixes with earlier results.

To view experiments on a remote machine, run `alag` there and forward the port with `ssh -L 6100:localhost:6100 my-server`.

## Speed

`logger.log` is built to stay out of your training loop. It only puts the values on an in-memory queue and returns. A background thread formats them and writes to disk about once a second.

You can pass GPU tensors straight to `logger.log`. The background thread reads them, so your training loop doesn't wait for the GPU the way it does with `loss.item()`.

On an RTX 3050 laptop GPU, a `logger.log` call with a GPU tensor took about 15 µs. A 6 ms training step was no slower with logging than without it, with or without system metrics. Any difference was smaller than the variation between runs.

`logger.log_image` does its work immediately, because matplotlib isn't thread-safe. Log images occasionally, not on every step.

Queued values are written when your program exits, including after an exception. If the process is killed outright, you can lose about the last second of values.

## What it logs

- **Scalars**, such as loss and accuracy.
- **Images**, such as custom graphs you make yourself.
- **Hyperparameters**, from the `config` you pass to `ALAG`.
- **Text samples**, with the wrong part marked, compared across runs.
- **Events and checkpoints**, shown as markers on the charts.
- **How the run was made**: command line, git commit and uncommitted changes, machine, GPUs and library versions.
- **Status**: running, stalled, NaN, killed, failed or finished, with an ETA.
- **System metrics**, if you turn them on.

### Watching runs

`alag watch logs/my-group/my-run` waits until the run ends and exits with a code that says how: 0 finished, 1 failed, 2 stalled, 3 NaN, 4 killed, 5 can't write logs. Meanwhile it prints a line every 5 minutes, such as `running · step 4,200 of 10,000 · val/loss 0.41 · ETA 3:42 am`.

A run is stalled when the process is alive but your code hasn't called `log()` for 10 minutes (change it with `stall_after=`), and killed when its heartbeat stops. `alag watch RUN --exec 'notify-send ...'` runs a command when it ends. `alag check RUN --expect metrics,samples,events` checks that a smoke run logged everything it should have. See the [docs](https://sandytheadventurer.github.io/alag/watching/) for details.

### Scripts and agents

`alag status` lists every run with its state, step, latest values and ETA, and `alag show RUN` gives everything about one run. Both take `--json`. `alag status --everywhere` covers every logs folder ALAG has used on the machine, and `--remote LINK` asks a machine serving with `--host`. See [Scripts and agents](https://sandytheadventurer.github.io/alag/agents/).

### System metrics

These are off by default. To turn them on, install the extra and pass `system_metrics=True`:

```sh
pip install 'alag[system]'
```

```python
logger = ALAG(group="my-group", experiment="my-experiment", system_metrics=True)
```

Every 10 seconds, a background thread logs CPU use, system RAM, your process's RAM, and its RAM together with child processes such as DataLoader workers, under `system/`. If `nvidia-smi` is available, it also logs utilization, memory, temperature and power for each GPU. GPU memory is the total in use on that card, including other programs.

Each sample uses your latest training step. Before your first `logger.log`, or during a long step, several samples share a step, so set **X axis** to **Time** to read these charts.

## Storage

Experiments are organized into groups. Each experiment is a plain folder inside its group's folder. There is no database or account.

```
logs/
└── my-group/
    ├── flags.json         # targets shared by the group
    ├── layout.json        # sections, pins, overlays and views set from code
    └── my-experiment/
        ├── config.json    # the experiment's settings
        ├── metrics.csv    # every scalar, appended as it is logged
        ├── meta.json      # tags and note
        └── images/        # logged images
```

`metrics.csv` has one row per logged value, so an experiment can add new metrics at any point and metrics logged at different intervals don't leave empty cells:

```csv
step,time,metric,value
100,1762444800.1,train/loss,0.42
100,1762444800.1,train/acc,0.81
200,1762444812.6,train/loss,0.37
200,1762444812.7,val/loss,0.45
```

## Viewing experiments

The `alag` command is a small compiled Rust program that generates an HTML page and serves it on localhost. The page updates about a second after your code logs a value. Runs with millions of rows open in a second or two: the server sends each curve thinned, keeping spikes and the best values exact, and sends more detail when you zoom in.

A panel on the left lists your groups and the experiments inside them, each with its state. Select experiments in the panel to compare them: each metric gets one chart, with a line for every selected experiment.

Besides charts and images, tabs show text samples side by side, every event, a results table with best and latest values against a baseline, hyperparameters, and how each run was made.

### Tables

The **Results**, **Hyperparameters** and **Run** tabs compare runs side by side. A **Layout** switch shows them **Wide** (a row per run), **Tall** (a column per run, for many settings) or as **Cards** (a small table per run). Settings that differ come first, and in Results the best value of each metric is bold.

### Arranging charts

Charts are grouped into sections by the part of the metric name before the first slash, so `val/loss` goes under `val`. From the viewer or from Python you can:

- **Pin** a chart or a whole section to the top, or **Hide** one.
- Draw several metrics on one chart with an **overlay**, such as `logger.overlay("loss", "train/loss", "val/loss")`.
- Save a **view**, a named set of charts such as the ones for a paper.
- Filter charts by name, and plot against step, time or any metric that only goes up, such as tokens seen.

These apply to the whole group, so they stay in place when you compare its experiments.

### Event lines

`logger.event("start of decay")` draws a labelled line on every chart. Checkpoints are ticks along the bottom. An event several runs share is drawn once, and the **Events** menu picks which ones show.

### Merging runs

**Merge** draws several runs as one line with a band of ± one standard deviation: runs that differ only by `seed`, or runs that share any setting you pick, such as `lr`.

### Flags

A flag sets a target, such as "`val/loss` should go below 0.5 by step 1,000". Set one with `logger.flag`, or with **Flag** on a chart, where clicking the chart fills in the values.

The flag is drawn on the chart, and each experiment in the group is listed as reached, missed or not yet. Verdicts use the line as plotted, so they follow your smoothing and seed settings.

### Notes and tags

Add these in the **Notes** tab or from Python. Tags appear in the left panel, and the filter box searches names, tags and notes.

### Archiving runs

Archive runs you're done with to hide them from the viewer, `alag status` and exports, without moving anything: in the **Notes** tab, with `logger.archive()`, or with `alag archive 'logs/sweep/*' --older-than 30d`.

### Removing runs

In the **Notes** tab, click **Move to trash** under a run, then click again to confirm. The folder moves to `logs/.trash/<group>/` and disappears from the viewer. To bring a run back, move its folder back into the group. To free the disk space, delete `logs/.trash`.

A run that logged something in the last 15 seconds may still be training, so it can't be moved until it stops.

### Exporting charts

Each chart's **⋯** menu has **SVG**, **PNG**, **PDF**, **CSV** and **LaTeX** downloads. Exports use a white background and match the current view, including every selected experiment, smoothing, zoom, log scale and flags.

**LaTeX** gives you a `pgfplots` figure to copy and paste. The data is included, so there's no file to upload, but long runs are thinned to keep it small enough for pdflatex. Your document needs:

```latex
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
```

### Sharing a report

`alag --export report.html` writes one HTML file that opens in any browser, with no server or install. It opens on the most recently updated group, with its experiments selected.

You can still select experiments, zoom, smooth, merge runs and export charts. It's a read-only snapshot, so it doesn't update, and notes, tags and flags can't be changed. You can rearrange charts, but the file opens as it was made next time. Archived runs are left out unless you pass `--include-archived`.

The file contains everything in the log folder, including every group, config, note and image. To share only part of it, export a folder with just those groups. Runs with many images can make the file large.

## Building wheels

`scripts/build-wheels.sh` builds the source package and every wheel into `dist/`. It needs only Docker.

## License

MIT
