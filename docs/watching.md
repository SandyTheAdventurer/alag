# Watching runs

Every run keeps a `status.json` that says whether it's running, finished or failed. The viewer shows it as a badge, and `alag watch` waits on it, so you don't need to write polling loops or check back on a job by hand.

## Run states

| State | Badge | Meaning |
|---|---|---|
| running | live | The process is alive and `log()` is being called. |
| stalled | stalled | The process is alive, but `log()` hasn't been called for a while. |
| NaN | NaN | A metric was NaN or infinite. The run may still be going. |
| log error | log error | Values can't be written, such as when the disk is full. ALAG keeps them and retries. |
| killed | killed | The heartbeat stopped: the process was killed, ran out of memory, or the machine went down. If its RAM use had come within 10% of the machine's total, the detail says "likely out of memory". |
| failed | failed | The program raised an exception. The traceback is in the Run tab. |
| finished | | The run ended normally. |

The logger writes a heartbeat every 5 seconds from its own thread, and separately records when your code last called `log()`. That keeps a hung training loop from looking alive just because system metrics are still being written, and tells a killed run apart from a finished one.

A run is **stalled** after 10 minutes without `log()`, or 20 of its usual gaps between calls if that's longer. To choose yourself, pass `stall_after` in seconds:

```python
logger = ALAG("my-group", "my-run", stall_after=1800)   # evaluation passes take 20 minutes
```

A run is **killed** after 30 seconds without a heartbeat.

!!! note "What ALAG can't tell"
    A program that ends with `sys.exit(1)` shows as finished, because Python doesn't tell exit handlers the exit code. A run stopped with `SIGTERM` or `SIGKILL` shows as killed.

## Progress and ETA

Tell ALAG the last step, and it estimates when the run will end from its speed over the last 5 minutes:

```python
logger = ALAG("my-group", "my-run", total_steps=50_000)
# or later, once you know:
logger.progress(50_000)
```

The ETA appears as a clock time, such as "ETA 3:42 pm", in the run list's tooltip, the Run tab and `alag watch`.

## `alag watch`

```sh
alag watch logs/my-group/my-run
```

This waits until the run finishes, fails, stalls, hits NaN, is killed or can't write its logs. Every 5 minutes, and whenever the state changes, it prints a line like:

```
1:15 am  running · step 4,200 of 10,000 · val/loss 0.41 · acc 0.87 · ETA 3:42 am
6:48 am  FAILED: RuntimeError: CUDA error: an illegal memory access was encountered · step 6,113 of 10,000
```

Use `--every 15` for a line every 15 minutes, or `--every 0` for only changes. If the run hasn't started yet, it waits for the folder to appear.

The exit code says what happened, so a script can react:

| Exit code | Meaning |
|---|---|
| 0 | finished |
| 1 | failed |
| 2 | stalled |
| 3 | NaN |
| 4 | killed |
| 5 | can't write logs |
| 6 | no status file (logged with ALAG before 0.2.0) |

For example, to start the evaluation only if training finished:

```sh
alag watch logs/my-group/my-run && python evaluate.py
```

### Running a command when it ends

`--exec` runs a command once the run ends, whatever happened, such as a desktop notification:

```sh
alag watch logs/my-group/my-run --exec 'notify-send "$ALAG_ID: $ALAG_STATE" "$ALAG_DETAIL"'
```

The command runs through `sh` (`cmd` on Windows) with these variables set:

| Variable | Value |
|---|---|
| `ALAG_RUN` | The run's folder |
| `ALAG_ID` | `group/run` |
| `ALAG_STATE` | `finished`, `failed`, `stalled`, `nan`, `killed`, `error` or `unknown` |
| `ALAG_DETAIL` | What happened, such as the exception |
| `ALAG_STEP` | The last step |
| `ALAG_CODE` | The exit code from the table above |

`alag watch` still exits with the run's code, whatever the command does.

## Messages from the run itself

`notify=` sends a message from the training process, so there's no second terminal to keep open. The quickest way to get one on your phone is [ntfy](https://ntfy.sh): install its app, subscribe to a topic with a name nobody will guess, and pass its address:

```python
logger = ALAG("my-group", "my-run", notify="https://ntfy.sh/my-secret-topic")
```

You get a message when the run finishes, fails, hits NaN, stalls, or reaches a [flag](logging.md#flags), with its step, time and main values. Send your own with `logger.notify("epoch 10 done")`.

Slack and Discord webhook addresses work too. Any other address gets a JSON `POST` with `title`, `message`, `run`, `event` and `step`. For anything else, pass a function:

```python
logger = ALAG("my-group", "my-run", notify=lambda title, message: send_email(title, message))
```

Messages go out in the background, and one that can't be sent warns once and never stops the run. The address isn't written to the logs, but keep it out of git: anyone who has it can post to it, and on ntfy.sh can read it.

A process that's killed can't send anything. To hear about that as well, use `alag watch --exec` above.

## `alag check`

After a short smoke run, check that it logged everything it should have:

```sh
alag check logs/my-group/smoke --expect metrics,samples,events,checkpoints,finished
```

```
✓ scalar values
✓ text samples
✗ events
✓ checkpoints
✓ finished (it's finished)
```

It exits with 1 if anything is missing. The kinds are `metrics`, `images`, `samples`, `events`, `checkpoints`, `record` (the run record), `finished`, `metric:NAME` for one metric, and `sample:KIND` for one kind of sample.
