# Vast remote

A small local control panel for a Vast.ai training box. Paste the `ssh` command
from Vast, and the page connects, follows the training log live, raises alerts at
the iterations you pick, and lets you run commands and move files.

It runs on Ubuntu (and other Linux) and on Windows. It needs only Python 3.10+
and the OpenSSH client: `sudo apt install openssh-client` on Ubuntu if `ssh` is
missing, already included with Windows. Your ssh key must already work for the
instance (the app never asks for a password or a key passphrase, so a key with a
passphrase has to be loaded in your ssh agent first, with `ssh-add`).

## Start it

| | Command | Shortcut |
|---|---|---|
| Ubuntu | `python3 vastai-tool/server.py` | `./vastai-tool/start.sh` |
| Windows | `python vastai-tool/server.py` | double-click `start.bat` |

The examples below use `python3`; on Windows type `python` instead. On Ubuntu
`./vastai-tool/vt.py ...` also works.

The page opens at http://127.0.0.1:8765 (over ssh or on a machine with no desktop
the address is only printed; add `--no-browser` to never open it). Paste the
ssh command (for example `ssh -p 7583 root@66.51.159.227 -L 8080:localhost:8080`)
and press Connect. The app keeps retrying until the box answers, remembers the
command for next time, and reconnects by itself if the link drops. Any `-L`
port forward in the command is kept open while connected.

## What is on the page

| Area | What it does |
|---|---|
| Iteration track | Current iteration, time left, and whether the run is alive. Click the track (or type numbers) to set an alert at an iteration. |
| Training metrics | Live charts of any metric in the log. Tick metrics in "All metrics and latest values" to chart them. |
| Shared console | Run commands on the remote. Gold entries are yours, violet ones were run by an AI agent. Start a line with `#` to leave a note. |
| Alerts | Iteration alerts, metric alerts (for example "Mean reward goes below 0"), and a history. Built-in alerts fire on a crash, NaN metrics, a stalled or finished run, and a lost connection. |
| Remote files | Browse the remote, download files or folders, drop files in to upload, and upload only the project files that changed. |

The app finds the newest training log on its own and streams it, so the page
moves with every iteration. If the run it is watching is not running and another
log starts growing (for example a run you started by hand in another tmux
session), it switches to that run and says so in the alert history. Use "Change
what to watch" to point it at another log or tmux session, or to turn the
automatic switch off, and "Start a run" to launch training in a new tmux session
with its output saved to a log.

Alerts show as a toast, a sound and (after you press "Turn on notifications") a
desktop notification. The browser tab has to stay open for those.

## For AI agents

`vt.py` talks to the running app, so everything an agent does appears in the
same console and alert list the human is watching. Actions are labelled with
`--who` (default `ai`).

```
python3 vastai-tool/vt.py status                       # connection and training state
python3 vastai-tool/vt.py --who Claude run "nvidia-smi"   # run on the remote, prints output
python3 vastai-tool/vt.py metrics --every 100          # metric table; --list shows every metric
python3 vastai-tool/vt.py wait --iter 2000             # block until reached (exit 0), run ended (2), timeout (3)
python3 vastai-tool/vt.py alert add 1000 2000 2500     # iteration alerts
python3 vastai-tool/vt.py alert metric "Mean reward" "<" 0
python3 vastai-tool/vt.py say "Checked iteration 2000, all healthy."
python3 vastai-tool/vt.py sync --dry                   # which project files differ from the remote
python3 vastai-tool/vt.py download /workspace/p2/logs/.../model_2999.pt src/p2_rl/expert1_prone_stand/checkpoint
python3 vastai-tool/vt.py --help
```

Notes for agents: the working folder persists between `run` calls; there is no
TTY, so avoid interactive programs; long commands can use `run --bg` and be read
later with `out ID`. In Git Bash on Windows, prefix commands that pass remote
paths with `MSYS_NO_PATHCONV=1`.

## Good to know

- The server listens on 127.0.0.1 only and every request needs a per-session
  token, so other machines and other websites cannot drive it.
- State lives in `vastai-tool/data/` (ssh command, alerts, session token). It is
  git-ignored, and on Linux the folder is created readable by you only.
- Ctrl+C, closing the terminal or `kill` all stop the app cleanly and close its
  port forwards.
- "Upload project changes" compares `src` and `pyproject.toml` with the remote
  project folder. Files whose text matches but whose line endings differ are
  listed and left unticked.
- Console history is kept in memory and is cleared when the app restarts.
