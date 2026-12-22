# ALAG

[![PyPI](https://img.shields.io/pypi/v/alag)](https://pypi.org/project/alag/)
[![Python](https://img.shields.io/pypi/pyversions/alag)](https://pypi.org/project/alag/)
[![CI](https://github.com/SandyTheAdventurer/alag/actions/workflows/ci.yml/badge.svg)](https://github.com/SandyTheAdventurer/alag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/SandyTheAdventurer/alag/blob/main/LICENSE)

**Experiment tracking that stays on your machine.** Log from your training code, then compare runs in a fast local viewer. There's no account to make, no server to run and no database: one `pip install`, and every run is a plain folder of CSV and JSON.

![The ALAG viewer comparing six training runs](https://raw.githubusercontent.com/SandyTheAdventurer/alag/main/docs/assets/viewer.png)

**[Try the live demo](https://sandytheadventurer.github.io/alag/demo.html)** · **[Read the docs](https://sandytheadventurer.github.io/alag/)** · **[Coming from TensorBoard](https://sandytheadventurer.github.io/alag/integrations/#coming-from-tensorboard)**

## Quick start

```sh
pip install alag
```

```python
from alag import ALAG

logger = ALAG("my-group", "my-experiment", config={"lr": 3e-4})

for step in range(1000):
    loss = train_step()
    logger.log({"train/loss": loss}, step=step)
```

```sh
alag    # opens ./logs at http://localhost:6100
```

Already using TensorBoard? Change one line and keep the rest of your code:

```python
from alag import SummaryWriter    # was: from torch.utils.tensorboard import SummaryWriter
```

## Why ALAG

- **Comparing runs is the point.** Every metric gets one chart with a line per run. Merge seeds into a mean with a band, plot a setting against a result, and rank runs in a results table against a baseline. Find the ones you want with `val/acc > 0.9 and lr < 1e-3`.
- **It knows how each run is doing.** Running, stalled, NaN, killed, failed or finished, with an ETA. `notify="https://ntfy.sh/my-topic"` messages your phone when it ends or needs you.
- **It stays out of your training loop.** `log()` puts values on a queue and returns, in about 15 µs even for GPU tensors. A background thread does the writing.
- **Your data stays yours.** Runs are folders of CSV and JSON. Read them with pandas, `grep`, or `alag.load`.
- **Big runs stay fast.** A run of 5 million values opens in about 1.5 seconds on a laptop, and zooming in fetches the detail.
- **Sharing is one command.** Export a single HTML file anyone can open, or serve a read-only link to another computer on your network.

## Works with what you use

| You use | Add |
|---|---|
| PyTorch | `logger.log(...)`, and `logger.watch(model)` for gradient and weight histograms |
| TensorBoard's API | `from alag import SummaryWriter` |
| PyTorch Lightning | `Trainer(logger=ALAGLogger("my-group"))` from `alag.lightning` |
| Hugging Face `Trainer` | `callbacks=[ALAGCallback()]` from `alag.huggingface` |
| Keras | `callbacks=[ALAGCallback("my-group")]` from `alag.keras` |
| Jupyter, VS Code or Colab | `alag.show()` puts the viewer in the notebook |
| Several GPUs | nothing: only rank 0 logs |
| pandas | `alag.load("logs/my-group")` gives a DataFrame |
| Checkpoints | `alag.best("logs/my-group", "val/loss").checkpoint` is the one to load |

See [Frameworks and notebooks](https://sandytheadventurer.github.io/alag/integrations/).

## What you can log

```python
logger.log({"train/loss": loss, "train/acc": acc}, step=step)   # scalars, GPU tensors too
logger.log_histogram("weights/layer1", model.layer1.weight)     # spread over steps
logger.log_image("confusion-matrix", fig)                       # files, figures, arrays
logger.log_sample("answers", question, output, expected=gold)   # text, wrong line marked
logger.event("start of decay")                                  # a line on every chart
logger.checkpoint("ckpt/step-1000.pt", val_loss=0.41)
logger.save_file("predictions.csv")                             # any file, kept with the run
logger.flag("val/loss", below=0.5, by_step=1000)                # a target to reach
logger.overlay("loss", "train/loss", "val/loss")                # two metrics, one chart
```

Each run also records how it was made: the command line, git commit and uncommitted changes, machine, GPUs, library versions, and everything it printed. Turn on `system_metrics=True` for CPU, RAM, disk and GPU use. See [Logging](https://sandytheadventurer.github.io/alag/logging/).

## The viewer

`alag` is a small compiled program that serves the viewer on localhost. It updates about a second after your code logs a value.

- **Charts**: one per metric, with smoothing, log scale, zoom, and an X axis of step, elapsed time, clock time or any metric that only goes up. Pin, hide, group into sections, overlay and save views.
- **Samples**: each run's text outputs side by side, with the first wrong line marked.
- **Results**: best and latest values per run, ranked, against a baseline.
- **Hyperparameters**: the settings that differ, and a plot of any setting against any result.
- **Run**: the command, commit, machine and packages behind each run, with its console output and saved files.
- **Notes**: notes, tags, archiving and trash.

Every chart exports to SVG, PNG, PDF, CSV or a pgfplots figure for LaTeX. See [Viewing](https://sandytheadventurer.github.io/alag/viewing/).

## How it compares

| | ALAG | TensorBoard | Weights & Biases |
|---|---|---|---|
| Account needed | No | No | Yes |
| Runs entirely on your machine | Yes | Yes | No, cloud by default |
| Logs are plain CSV and JSON | Yes | No, protobuf event files | No |
| Merge seeds into mean ± std | Yes | No | Yes |
| Spots stalled, NaN and killed runs | Yes | No | Partly |
| Text samples with wrong lines marked | Yes | No | No |
| Histograms | Yes | Yes | Yes |
| Hosted team dashboards | No | No | Yes |

If your team shares a hosted dashboard, Weights & Biases does that and ALAG doesn't. If you want to log, look and compare on your own machine, that's what ALAG is for.

## Commands

```sh
alag                          # serve ./logs at http://localhost:6100
alag path/to/logs --port 8000
alag --export report.html     # one HTML file to send to someone
alag --host 0.0.0.0           # read-only links for other computers on your network
alag status                   # every run, its state and latest values
alag watch logs/my-group/run  # wait until it finishes, fails, stalls or hits NaN
```

On a remote machine, run `alag` there and forward the port: `ssh -L 6100:localhost:6100 my-server`. `alag status` and `alag show` take `--json` for scripts and coding agents; see [Scripts and agents](https://sandytheadventurer.github.io/alag/agents/).

## Storage

```
logs/
└── my-group/
    ├── flags.json            # targets shared by the group
    ├── layout.json           # sections, pins, overlays and views set from code
    └── my-experiment/
        ├── config.json       # the experiment's settings
        ├── metrics.csv       # every scalar, appended as it is logged
        ├── histograms.jsonl  # histograms, one per line
        ├── samples.jsonl     # text samples
        ├── events.jsonl      # events, text lines and checkpoints
        ├── meta.json         # tags and note
        ├── console.log       # what the script printed
        ├── files/            # files saved with save_file
        └── images/           # logged images
```

`metrics.csv` has one row per value, so a run can add metrics at any point:

```csv
step,time,metric,value
100,1762444800.1,train/loss,0.42
100,1762444800.1,train/acc,0.81
200,1762444812.6,train/loss,0.37
```

## Install notes

Wheels are built for Linux (x86-64 and ARM, glibc 2.17 or newer), macOS (Intel and Apple Silicon) and Windows, for Python 3.9 and newer. On any other platform pip builds ALAG from source, which needs [Rust](https://rustup.rs). For system metrics, install `pip install 'alag[system]'`.

To build every wheel yourself, `scripts/build-wheels.sh` writes them to `dist/`. It needs only Docker.

## License

MIT
