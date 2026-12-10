# Viewing

```sh
alag                          # serves ./logs at http://localhost:6100
alag path/to/logs --port 8000
```

`alag` is a small compiled Rust program that serves the viewer on localhost only. If port 6100 is taken, it tries the next ones.

The page updates while your experiments are training. The server tells it as soon as a run's files change, so new values appear about a second after `log()`. If that connection drops, the page checks every two seconds instead.

## From another computer

To view a machine's runs from another computer on your network, without SSH:

```sh
alag --host 0.0.0.0
```

```
ALAG is serving logs read-only. Open this link on another computer:
  http://192.168.1.20:6100/?token=6f1c...
```

Only the link works: the token in it is new each time. In this mode nothing can be changed: notes, tags, flags, sections, pins and trash are turned off.

!!! warning
    It's plain HTTP, so anyone on the same network who sees the link can read your experiments. Use it at home or on a network you trust.

To view experiments on a remote machine, run `alag` there and forward the port:

```sh
ssh -L 6100:localhost:6100 my-server
```

## Comparing runs

A panel on the left lists your groups and the experiments inside them. Select experiments to compare them: each metric gets one chart, with a line for every selected experiment. The filter box searches names, tags and notes.

Each run shows its [state](watching.md): **live**, **stalled**, **NaN**, **log error**, **killed** or **failed**. Hover over a run's name for details, such as its step and ETA.

Above the charts (the bar only shows what applies to the open tab):

- **Filter charts** keeps the charts whose names match. Press `/` to jump to it. Words must all match, `-word` leaves names out, and `/regex/` uses a regular expression.
- **Smoothing** applies an exponential moving average. The raw line stays faintly behind it.
- **X axis** is the step, the time since the run started, or any metric that never goes down, such as tokens seen.
- **Log Y** uses a logarithmic y-axis.
- **Events ▾** chooses which events are drawn on the charts (see below).
- **Merge** draws runs as one line with a band (see below).
- **View** opens a saved view, and **Select** selects charts to pin, hide, overlay or save as a view.

These settings are remembered in your browser.

Drag across a chart to zoom in. Double-click or press **Reset zoom** to zoom out. Hover to read every run's value at that point.

## Tabs

- **Charts**: one chart per metric, grouped into sections.
- **Images**: each image name with a step slider, side by side for every selected run.
- **Samples**: text samples, compared across runs (see below).
- **Events**: every event, text line and checkpoint, newest first, with its clock time.
- **Results**: the best and latest value of each metric beside the settings that differ (see below).
- **Hyperparameters**: each setting in the runs' `config`. Settings that differ come first, in bold. Click a setting to sort the runs by it, or tick **Only what differs** to hide the rest.
- **Run**: how each run was made, compared the same way, with each session, its traceback if it failed, and its uncommitted changes.
- **Notes**: edit each run's tags and note, archive the run, or move it to trash.

### Table layouts

Results, Hyperparameters and Run have a **Layout** switch:

- **Wide**: a row per run and a column per setting.
- **Tall**: a column per run and a row per setting. This suits a few runs with many settings.
- **Cards**: a small table for each run.

Until you pick one, the table is Tall when there are more settings than runs, and Wide otherwise. Your choice is remembered for each tab.

## Results

The **Results** tab has a row for each run, the settings that differ, and for each metric the best and the latest value. Click a column to sort by it.

Best means lowest or highest: ALAG guesses from the name (`loss` and `err` lower, `acc`, `f1` and `bleu` higher). For other names, say which with `logger.goal("my_metric", "max")`; metrics it can't tell only show the latest value.

The best value of each metric among the runs is bold. Pick a **Baseline** to show every other run's difference from it, in green when better and red when worse. **Copy Markdown** and **Copy LaTeX** copy the table as laid out on screen (Cards copy like Tall), for a notes file or a paper.

## Samples

![The Samples tab, with each run's first wrong line highlighted](assets/samples.png)

The **Samples** tab starts with a table of where each run first goes wrong: how many cases are right, wrong from line 1, line 2 and so on, using the latest sample of each case.

Below it, pick a case to see its input and expected answer once, then each run's output with the wrong lines highlighted. ✓ and ✗ in the list show each run's verdict. Tick **Only cases where runs differ** to find the interesting ones, or type to filter. If a run logged a case at several steps, choose the step on its card.

## Sections, pins, hidden charts and views

Charts are grouped into sections by the part of the metric name before the first slash, so `val/loss` goes under `val` and `system/cpu_percent` goes under `system`. To choose a section yourself, use **Section** on a chart or `logger.section`.

- **Pin** on a chart or image, or `logger.pin`, moves it to the top of its tab.
- **Pin section** beside a section's heading, or `logger.pin_section`, moves the whole section up. Metrics logged into it later are pinned too.
- **Hide** on a chart, or `logger.hide`, moves it out of the way. The end of the page says how many are hidden, with a button to show them.
- **Select** turns on select mode: click charts to select them, then **Pin**, **Overlay**, **Hide** or **Save as view** in the bar at the bottom. Esc leaves select mode.
- A **view** is a named list of charts, shown in that order and nothing else. Open one from the **View** menu. Make one in select mode or with `logger.view("paper", "val/loss", "val/acc")`.

The page shows a view if one is open. Otherwise it shows pinned charts, pinned sections, overlays, the other sections, then the hidden-charts line.

All of these apply to the whole group, so they stay in place when you compare its experiments.

## Overlays

An overlay draws several metrics on one chart, such as training and validation loss. Make one with **Overlay** on a chart, by selecting charts and pressing **Overlay**, or with `logger.overlay("loss", "train/loss", "val/loss")`. Overlays have their own section, and the metrics keep their own charts.

- With one run, each metric gets its own color, up to 8.
- With several runs, color shows the run as everywhere else, and the line style shows the metric: solid, dashed, dotted, dash-dot. That allows up to 4 metrics. The key under the title says which is which.
- There is one y-axis. **Normalize** scales each line to 0–1 within the visible range, for metrics of different size. The tooltip still shows real values.
- **Edit** adds or removes metrics, and **Delete** removes the overlay.

## Event lines

Events from `logger.event` are drawn as dashed lines with their names at the top of the chart. When names would overlap they move to a second row, and the tooltip lists any left out.

- Color shows the run. When two or more runs have the same event at the same place, such as "start of decay" in a sweep, it's drawn once in grey, and the tooltip names the runs.
- Checkpoints are short ticks along the bottom.
- Resumed runs get a thin grey line labelled "resumed", and a failure gets a line labelled "failed".
- **Events ▾** turns each event name, checkpoints and resumes on or off.

SVG, PNG, PDF and LaTeX exports include the lines.

## Merging runs

**Merge** draws several runs as one line, the mean, with a band of one sample standard deviation:

- **Seeds** merges runs in the same group whose configs differ only by a key named `seed`. Runs with no `seed` stay separate.
- **By `setting`** merges runs that have the same value of that setting, such as **By lr**. The menu lists the settings that differ between the selected runs.

Smoothing is applied to each run before merging. The Results table merges the same way.

## Flags

A flag sets a target, such as "`val/loss` should go below 0.5 by step 1,000". Set one with `logger.flag`, or with **Flag** on a chart, where clicking the chart fills in the values.

The flag is drawn on the chart, and each experiment in the group is listed as reached, missed or not yet. Verdicts use the line as plotted, so they follow your smoothing and seed settings.

## Archiving runs

Archiving hides a run you don't need to see any more, without moving or deleting anything. In the **Notes** tab, click **Archive** under a run, or select several runs and use **Archive the selected runs**. From Python, call `logger.archive()` or `alag.archive("logs/my-group/old-*")`. From a terminal:

```sh
alag archive logs/my-group/old-run logs/other-group
alag archive 'logs/sweep/*' --older-than 30d --dry-run   # see what it would do first
alag unarchive logs/my-group/old-run
```

Archived runs are hidden from the run list, `alag status` and exports. Tick **Show archived** under the run list to see them again. The CLI skips runs that are still running unless you pass `--include-live`.

## Long runs

A run whose `metrics.csv` is over 16 MB, about 300,000 rows, isn't downloaded whole. The server sends each metric thinned to the first, last, lowest and highest point of each stretch of the curve, so spikes, NaN gaps and the best and latest values stay exact. Zooming in asks for that range in more detail, and shows every point once there are few enough.

A 5-million-row run opens in about a second and a half. The server keeps up to 512 MB of parsed runs in memory; change that with `--cache-mb`. CSV downloads of long runs still include every row.

## Removing runs

In the **Notes** tab, click **Move to trash** under a run, then click again to confirm. The folder moves to `logs/.trash/<group>/` and disappears from the viewer. To bring a run back, move its folder back into the group. To free the disk space, delete `logs/.trash`.

A run that logged something in the last 15 seconds may still be training, so it can't be moved until it stops.
