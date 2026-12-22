# Sharing

## Exporting charts

Each chart's **⋯** menu has **SVG**, **PNG**, **PDF**, **CSV** and **LaTeX** downloads. Exports use a white background and match the current view, including every selected experiment, smoothing, zoom, log scale, flags and event lines. An overlay's CSV has a `metric` column, and always holds real values, even when the chart is normalized.

**LaTeX** gives you a `pgfplots` figure to copy and paste. The data is included, so there's no file to upload, but long runs are thinned to keep it small enough for pdflatex. Your document needs:

```latex
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
```

## Sharing a report

```sh
alag --export report.html
alag path/to/logs --export report.html
```

This writes one HTML file that opens in any browser, with no server or install. It opens on the most recently updated group, with its experiments selected. The [live demo](demo.html) on this site is one of these files.

You can still select experiments, zoom, smooth, merge runs, open views, export charts, and look at samples, events, results and run records. It's a read-only snapshot, so it doesn't update, and notes, tags and flags can't be changed. You can pin, hide and overlay charts, but the file opens as it was made next time.

Archived runs are left out; `--include-archived` puts them in. Runs over 16 MB keep 20,000 points per metric, the lowest and highest of each stretch so spikes stay, and `alag` prints which runs were thinned. `--full` keeps every row.

!!! warning "The file holds everything"
    The file contains everything in the log folder, including every group, config, note, image and uncommitted change, and the last 64 kB of each run's console output. Check that your scripts don't print passwords or tokens. [Saved files](logging.md#files) are listed, not included. To share only part of it, export a folder with just those groups. Runs with many images can make the file large.
