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
ALAG is serving logs read-only. Open one of these links on another computer:
  http://192.168.1.20:6100/?token=6f1c...  (wlan0)
  http://10.8.0.4:6100/?token=6f1c...      (tailscale0)
```

There's a link for each network the machine is on (Wi-Fi, Ethernet, a VPN), so pick the one the other computer shares. Only these links work: the token in them is new each time.

On these links nothing in the logs folder can be changed: notes, tags, flags and trash are turned off. Pins, sections, hidden charts, overlays and views still work, because they're kept in the browser (see [below](#sections-pins-hidden-charts-and-views)).

!!! warning
    It's plain HTTP, so anyone on the same network who sees the link can read your experiments. Use it at home or on a network you trust.

To view experiments on a remote machine, run `alag` there and forward the port:

```sh
ssh -L 6100:localhost:6100 my-server
```

## Comparing runs

A panel on the left lists your groups and the experiments inside them. Select experiments to compare them: each metric gets one chart, with a line for every selected experiment. The filter box searches names, tags and notes. When something is training, a **Live** button beside it shows only the runs that are training or stalled, with their step and ETA. **Alt**-click a run to show it alone, and **Shift**-click to select every run from the last one you clicked. On a phone the list opens from the **Runs** button.

### Searching by value

The filter box also takes conditions on metrics, settings and the run itself:

```
val/acc > 0.9 and lr < 1e-3
state = failed or tag = baseline
optimizer.name = adamw and not note ~ warmup
```

- Compare with `<`, `<=`, `>`, `>=`, `=`, `!=` and `~` (contains). Combine with `and`, `or`, `not` and brackets.
- A **metric** counts as its best value, or its latest when ALAG can't tell which way is better. Put `last:`, `min:` or `max:` in front to choose, as in `last:val/loss < 0.5`.
- A **setting** goes by its full name, such as `optimizer.lr`, or its last part when only one setting ends that way.
- `state`, `step`, `name`, `group`, `tag` and `note` are about the run.
- Put quotes around anything with spaces or `=` in it: `name ~ "lr=0.1"`.

`alag status --where '…'` and `alag.find(path, "…")` take the same searches. An exported file has no server to ask, so there the box only filters by name, tag and note.

The page opens on the newest run's group. A group of more than 8 runs opens on its newest run, with a button to show the rest.

Beside each run is one metric: its best value (or its latest, when ALAG can't tell which way is better) and a small curve. It starts with the main metric, and three menus above the list change what you see:

- **Show** picks the metric, or none.
- **Sort** orders each group's runs by name, by that value with the best first, or newest first.
- **Color** gives each run its own color, or colors runs by a setting such as `lr`. Numbers go along one hue from small to large, so a trend across a sweep shows; text settings such as the optimizer get a color each. The line above the charts says which color is which.

A run that isn't going normally shows its [state](watching.md): **live**, **stalled**, **NaN**, **log error**, **killed** or **failed**. A finished run shows none. Hover over a run's name for details, such as its step and ETA.

Runs 1 to 4 are drawn as solid lines and runs 5 to 8 as dashed ones, so lines can be told apart by more than color. The colors within each four are picked to stay apart for red-green and blue-yellow color blindness.

Above the charts (the bar only shows what applies to the open tab):

- **Filter charts** keeps the charts whose names match. Press `/` to jump to it. Words must all match, `-word` leaves names out, and `/regex/` uses a regular expression.
- **Smoothing** applies an exponential moving average. The raw line stays faintly behind it.
- **X axis** is the step, the **Elapsed time** since the run started, the **Clock time** (to see which runs overlapped, or where one paused), or any metric that never goes down, such as tokens seen.
- **Log Y** uses a logarithmic y-axis.
- **Events** chooses which events are drawn on the charts (see below).
- **Merge** draws runs as one line with a band (see below).
- Charts marked **median and spread** are [histograms](logging.md#histograms): each run's median, with bands for the middle 68% and 96% when three or fewer runs are shown.
- **View** opens a saved view, and **Select** selects charts to pin, hide, overlay or save as a view.

These settings are remembered in your browser. On a phone they open from the **Options** button.

With many runs selected, the line of run names above the charts shows as many as fit; **+N more** opens the rest.

Drag across a chart to zoom in. Double-click or press **Reset zoom** to zoom out. Hover to read every run's value at that point, highest first, with the line nearest the pointer brought forward. With more than 10 runs the tooltip lists the five highest, the five lowest and the nearest. Every other chart marks the same position. You can also click a chart and use the arrow keys, which a screen reader reads out; **Home** and **End** jump to the ends.

Each chart has **Pin** and **Hide** buttons. The **⋯** button holds the rest: **Expand**, **Move to section**, **Flag a target**, **Overlay other metrics** (or **Edit metrics**, **Normalize** and **Delete overlay** on an overlay) and the downloads.

**Expand**, or **Enter** on a chart, fills the window with it, beside a list of its runs by latest value. Point at a run in the list to bring its line forward. Esc goes back.

When one line runs far above or below the others, like a run that diverged, the chart is scaled to the rest so they don't flatten. A small arrow marks where the line leaves the chart, and a note under the title names it, with **Show all** and **Use Log Y**. A line that is apart from the others from the start, such as a higher learning rate, is drawn in full.

A run that failed, was killed or hit NaN ends with a cross at its last value, and the tooltip says where it ended.

Press `?`, or **Help** at the top of the run list, for the keyboard shortcuts. `1` to `8` open the tabs.

## Linking to what you see

The address in your browser keeps the open tab, the selected runs and their colors, the zoom, smoothing, axes, merging, chart filter, baseline and table sorting. So reloading the page keeps your place, the back button returns to the tab before, and copying the address gives someone else the same view.

Pins, sections, hidden charts, overlays and saved views aren't part of the link, since those are [each person's own](#your-layout-and-the-codes-layout). Opening a link doesn't change your saved settings until you change something yourself. If some of its runs have been archived or moved, a notice says how many.

An address starting with `localhost` only opens on your own computer. To send one to someone else, use a [shared address](#from-another-computer).

## Tabs

- **Charts**: one chart per metric, grouped into sections.
- **Images**: each image name with a step slider, side by side for every selected run.
- **Samples**: text samples, compared across runs (see below).
- **Events**: every event, text line and checkpoint, newest first, with its clock time.
- **Results**: the best and latest value of each metric beside the settings that differ (see below).
- **Hyperparameters**: each setting in the runs' `config`. Settings that differ come first, in bold. Click a setting to sort the runs by it, or tick **Only what differs** to hide the rest; the values every run shares are then listed in a fold-out under the table. Under it, **Setting against result** plots one setting against one metric, a point per run, such as `lr` against the best `val/loss`. Numbers that span 20 times or more, like learning rates, get a log scale; text settings such as the optimizer are spread out as categories.
- **Run**: how each run was made, compared the same way, with each session, its traceback if it failed, its uncommitted changes, its saved files, and its console output, which follows along while the run is going and is open already for a run that ended badly. It starts with **Only what differs** ticked.
- **Notes**: edit each run's tags and note, archive the run, or move it to trash.

### Table layouts

Results, Hyperparameters and Run have a **Layout** switch:

- **Auto**, the default: Tall when there are more settings than runs, and Wide otherwise.
- **Wide**: a row per run and a column per setting.
- **Tall**: a column per run and a row per setting. This suits a few runs with many settings.
- **Cards**: a small table for each run.

Your choice is remembered for each tab.

## Results

The **Results** tab has a row for each run with its status and the last step it reached, the settings that differ, and for each metric the best and the latest value.

Runs are ranked by the main metric: the first `val`, `test` or `eval` metric whose direction is known, best first. Pick another with **Sort runs by**, or click a column.

Best means lowest or highest: ALAG guesses from the name (`loss` and `err` lower, `acc`, `f1` and `bleu` higher). For other names, say which with `logger.goal("my_metric", "max")`; metrics it can't tell only show the latest value.

The best value of each metric among the runs is bold, and so is any value that shows the same. A run that failed, was killed or hit NaN is greyed out and never counted as best, since its numbers stop early. Pick a **Baseline** to show every other run's difference from it, marked better or worse, for metrics whose direction is known. **Copy Markdown** and **Copy LaTeX** copy the table as laid out on screen (Cards copy like Tall), for a notes file or a paper.

Large numbers are shortened, such as 34.4M tokens.

## Samples

![The Samples tab, with each run's first wrong line highlighted](assets/samples.png)

The **Samples** tab starts with a table of where each run first goes wrong: how many cases are right, wrong from line 1, line 2 and so on, using the latest sample of each case.

Below it, pick a case to see its input and expected answer once, then each run's output with the wrong lines highlighted. ✓ and ✗ in the list show each run's verdict. Tick **Only cases where runs differ** to find the interesting ones, or type to filter. If a run logged a case at several steps, choose the step on its card.

## Sections, pins, hidden charts and views

Charts are grouped into sections by the part of the metric name before the first slash, so `val/loss` goes under `val` and `system/cpu_percent` goes under `system`. To choose a section yourself, use **Move to section** in a chart's **⋯** menu, or `logger.section`. Sections with one chart each share a row.

- **Pin** on a chart or image, or `logger.pin`, moves it to the top of its tab.
- **Pin** beside a section's heading, or `logger.pin_section`, moves the whole section up. Metrics logged into it later are pinned too.
- **Hide** on a chart, or `logger.hide`, moves it out of the way. The end of the page says how many are hidden, with a button to show them.
- **Select** turns on select mode: click charts to select them, then **Pin**, **Overlay**, **Hide** or **Save as view** in the bar at the bottom. Esc leaves select mode.
- A **view** is a named list of charts, shown in that order and nothing else. Open one from the **View** menu. Make one in select mode or with `logger.view("paper", "val/loss", "val/acc")`.

The page shows a view if one is open. Otherwise it shows pinned charts, pinned sections, overlays, the other sections, then the hidden-charts line.

All of these apply to the whole group, so they stay in place when you compare its experiments.

### Your layout and the code's layout

What you set from code (`logger.pin`, `logger.section`, `logger.hide`, `logger.overlay`, `logger.view`) is saved in the group's `layout.json` and shows for everyone. What you change in the viewer is yours: it's kept in this browser, on top of the code's layout, and never written to the logs folder. So it works on shared links too, and nobody else's page changes. A chart your code pins later still shows up pinned, unless you've unpinned it.

When you've changed anything, a line at the end of the Charts tab says so, with two buttons:

- **Reset** drops your changes and goes back to the code's layout. **Undo** in the notice brings them back.
- **Copy as code** gives the `logger.pin(...)`, `logger.overlay(...)` and other lines that make your changes part of the training script, so they show for everyone and in every browser. Things you undid that the code sets, such as unpinning a chart the code pins, are listed as lines to remove from your script.

Browser storage belongs to one address and one browser: `localhost:6100` and `192.168.1.20:6100` keep separate layouts. Use **Copy as code** for an overlay or view you want to keep.

## Overlays

An overlay draws several metrics on one chart, such as training and validation loss. Make one with **Overlay other metrics** in a chart's **⋯** menu, by selecting charts and pressing **Overlay**, or with `logger.overlay("loss", "train/loss", "val/loss")`. Overlays have their own section, and the metrics keep their own charts.

- Color shows the run, as on every other chart, and the line style shows the metric: solid, dashed, dotted, dash-dot. That allows up to 4 metrics. The key under the title says which is which.
- There is one y-axis. **Normalize** scales each line to 0–1 within the visible range, for metrics of different size. The tooltip still shows real values.
- **Edit metrics** adds or removes metrics, and **Delete overlay** removes it, with **Undo** for a few seconds.

## Event lines

Events from `logger.event` are drawn as dashed lines with their names at the top of the chart. When names would overlap they move to a second or third row, and the tooltip lists any left out.

- Color shows the run. When two or more runs have the same event at the same place, such as "start of decay" in a sweep, it's drawn once in grey, and the tooltip names the runs.
- Checkpoints are short ticks along the bottom.
- Resumed runs get a thin grey line labelled "resumed", and a failure gets a line labelled "failed".
- **Events** turns each event name, checkpoints and resumes on or off.

SVG, PNG, PDF and LaTeX exports include the lines.

## Merging runs

**Merge** draws several runs as one line, the mean, with a band of one sample standard deviation:

- **Seeds** merges runs in the same group whose configs differ only by a key named `seed`. Runs with no `seed` stay separate.
- **By `setting`** merges runs that have the same value of that setting, such as **By lr**. The menu lists the settings that differ between the selected runs.

Smoothing is applied to each run before merging. The Results table merges the same way.

## Flags

A flag sets a target, such as "`val/loss` should go below 0.5 by step 1,000". Set one with `logger.flag`, or with **Flag a target** in a chart's **⋯** menu, where clicking the chart fills in the values.

The flag is drawn on the chart. Under the chart, one line says how many runs reached it; open it to see each run as reached, missed or not yet. Verdicts use the line as plotted, so they follow your smoothing and seed settings.

## Archiving runs

Archiving hides a run you don't need to see any more, without moving or deleting anything. In the **Notes** tab, click **Archive** under a run, or select several runs and use **Archive all selected runs** at the end of the page. A notice offers **Undo** for a few seconds. From Python, call `logger.archive()` or `alag.archive("logs/my-group/old-*")`. From a terminal:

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
