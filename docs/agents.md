# Scripts and agents

`alag status` and `alag show` answer "how are my runs doing?" in one command, so a script or a coding agent doesn't need to read the files itself or write its own polling loop. Both print plain text by default and JSON with `--json`.

## `alag status`

```sh
alag status                      # every run under ./logs, newest first
alag status logs/my-group        # one group, or one run, or several paths
alag status 'logs/sweep/lr-*'    # patterns work too
alag status --live               # only runs that are still running
alag status --where 'val/acc > 0.9 and lr < 1e-3'   # only runs that match
alag status --everywhere         # every logs folder ALAG has written to on this machine
```

```
cifar/lr-1e-2  FAILED    FloatingPointError: loss is NaN · step 1,050 of 3,000 · 2m ago · train/loss NaN · val/acc 0.8803
cifar/lr-1e-3  running   step 2,410 of 3,000 · 4s ago · train/loss 0.143 · val/acc 0.9064 · ETA 3:42 pm
cifar/lr-3e-4  finished  step 3,000 of 3,000 · 1h ago · train/loss 0.2319 · val/acc 0.8763
```

Archived runs are left out; `--all` includes them. `--where` takes the same [searches](viewing.md#searching-by-value) as the viewer.

`--everywhere` works because the logger notes each logs folder it uses in a small file, `~/.local/share/alag/roots` (`%LOCALAPPDATA%\alag\roots` on Windows). Set `ALAG_NO_REGISTRY=1` to turn that off.

## `alag show`

Everything about one run: its state, how it was made, every metric's last and best value and trend, recent events and checkpoints, sample counts, and its files.

```sh
alag show logs/cifar/lr-1e-3
alag show logs/cifar/lr-1e-3 --curve val/loss --points 20   # adds the curve, averaged into 20 stretches
```

## JSON

With `--json`, both print one JSON object. Every object has `schema` (currently `1`), the `alag` version, and `now` (Unix time). A field may be added in a later version, but none will be renamed or removed without a new schema number. NaN and infinite values are `null`, so any JSON parser can read the output.

`alag status --json` has a `runs` list. Each run has:

| Field | Meaning |
|---|---|
| `id`, `group`, `experiment`, `path` | Which run |
| `state` | `running`, `stalled`, `nan`, `error`, `killed`, `failed`, `finished` or `unknown` |
| `detail` | What happened, in words |
| `alive` | Whether the process is still running |
| `step`, `total_steps`, `progress` | How far it got |
| `eta`, `eta_text`, `steps_per_second` | When it should end |
| `started`, `last_log`, `heartbeat`, `ended`, `last_active` | Unix times |
| `host`, `pid` | Where it runs |
| `nan`, `error` | The NaN metric, or the traceback |
| `peak_ram_gb`, `ram_total_gb` | Highest RAM use, and the machine's RAM |
| `latest` | The last value of each metric, as `{"step": …, "value": …}` |
| `tags`, `archived` | From the run's `meta.json` |

For example, to list failed runs with `jq`:

```sh
alag status --json | jq -r '.runs[] | select(.state == "failed") | .id + ": " + .detail'
```

## From another computer

When the PC runs `alag --host 0.0.0.0`, the laptop can ask it directly, with the link `alag` printed:

```sh
alag status --remote 'http://192.168.1.20:6100/?token=6f1c...'
alag show cifar/lr-1e-3 --remote 'http://192.168.1.20:6100/?token=6f1c...'
```

The same answers come from the server's HTTP API, sending the token as a header:

```sh
curl -H "Authorization: Bearer 6f1c..." 'http://192.168.1.20:6100/api/status'
curl -H "Authorization: Bearer 6f1c..." 'http://192.168.1.20:6100/api/show?g=cifar&e=lr-1e-3'
```

`/api/status` takes `all=1` and `live=1`. `/api/show` takes `curve=METRIC` and `points=N`. On localhost no token is needed.

## Waiting

To wait for a run to end, use [`alag watch`](watching.md#alag-watch), which exits with a code that says what happened.
