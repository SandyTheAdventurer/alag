# Storage

Experiments are organized into groups. Each experiment is a plain folder inside its group's folder. There is no database or account, so you can copy, back up, delete or read runs with any tool.

```
logs/
├── .trash/                # runs moved to trash from the viewer
└── my-group/
    ├── flags.json         # targets shared by the group
    ├── layout.json        # sections, pins, hidden charts, overlays and views set from code
    └── my-experiment/
        ├── config.json    # the experiment's settings
        ├── metrics.csv    # every scalar, appended as it is logged
        ├── samples.jsonl  # text samples, one JSON object per line
        ├── events.jsonl   # events, text lines and checkpoints
        ├── histograms.jsonl  # histograms, one per line, with bin counts
        ├── status.json    # running, finished or failed, with a heartbeat
        ├── run.json       # how the run was made, one entry per session
        ├── git-1.diff     # uncommitted changes when session 1 started
        ├── meta.json      # tags, note, and when it was archived
        ├── console.log    # what the script printed
        ├── files/         # files saved with save_file
        └── images/        # logged images, as <name>/<step>.png
```

`metrics.csv` has one row per logged value, so an experiment can add new metrics at any point and metrics logged at different intervals don't leave empty cells:

```csv
step,time,metric,value
100,1762444800.1,train/loss,0.42
100,1762444800.1,train/acc,0.81
200,1762444812.6,train/loss,0.37
200,1762444812.7,val/loss,0.45
```

`time` is Unix time in seconds. Several processes can add to the same run safely: each writes whole lines at once. To load a run in pandas and get one column per metric:

```python
import pandas as pd

df = pd.read_csv("logs/my-group/my-experiment/metrics.csv")
wide = df.pivot_table(index="step", columns="metric", values="value")
```

The logger also adds each logs folder it uses to `~/.local/share/alag/roots` (`%LOCALAPPDATA%\alag\roots` on Windows), one path per line, for `alag status --everywhere`. Set `ALAG_NO_REGISTRY=1` to turn that off.
