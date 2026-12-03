#!/usr/bin/env python3
"""vt: command-line door into the running Vast remote app.

Made for AI agents (and for scripts): everything done here shows up live in the
browser, in the same console and alert list the human is looking at.

  python3 vastai-tool/vt.py status
  python3 vastai-tool/vt.py run "nvidia-smi"
  python3 vastai-tool/vt.py wait --iter 2000
  python3 vastai-tool/vt.py --help

(on Windows the command is `python`)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
START = ("python" if os.name == "nt" else "python3") + " vastai-tool/server.py"


def server() -> dict:
  try:
    return json.loads((DATA / "server.json").read_text(encoding="utf-8"))
  except (OSError, ValueError):
    sys.exit(f"Vast remote is not running. Start it first:  {START}")


def call(path: str, body: dict | None = None, timeout: float = 60):
  info = server()
  req = urllib.request.Request(
    f"http://127.0.0.1:{info['port']}{path}",
    data=json.dumps(body).encode("utf-8") if body is not None else None,
    headers={"X-VT-Token": info["token"], "Content-Type": "application/json"},
    method="POST" if body is not None else "GET")
  try:
    with urllib.request.urlopen(req, timeout=timeout) as r:
      return json.loads(r.read())
  except urllib.error.HTTPError as exc:
    try:
      msg = json.loads(exc.read()).get("error", str(exc))
    except ValueError:
      msg = str(exc)
    sys.exit(f"error: {msg}")
  except urllib.error.URLError as exc:
    sys.exit(f"Vast remote is not reachable ({exc.reason}). Start it:  {START}")


def fmt(v) -> str:
  if v is None:
    return "nan"
  a = abs(v)
  return f"{v:.0f}" if a >= 1000 else f"{v:.2f}" if a >= 10 else f"{v:.4f}"


def status_text(s: dict) -> str:
  c, t = s["conn"], s["train"]
  lines = [f"connection: {c['status']} {c['label']}" + (f"  ({c['error']})" if c["error"] else "")]
  for g in c["gpu"]:
    lines.append(f"gpu: {g['name']}  {g['util']}%  {g['mem_used']}/{g['mem_total']} MiB  {g['temp']} C")
  lines.append(f"watching: log={s['config']['log_path'] or '-'}  tmux={s['config']['tmux_session'] or '-'}")
  if t["it"] is None:
    lines.append("training: no iterations seen" + ("" if t["log_found"] else " (log file not found)"))
  else:
    state = "finished" if t["finished"] else "running" if t["alive"] else "stopped"
    age = f"{s['now'] - t['last_row_t']:.0f}s ago" if t["last_row_t"] else "-"
    lines.append(f"training: {state}  iteration {t['it']}/{t['total']}  eta {t['eta'] or '-'}  "
                 f"elapsed {t['elapsed'] or '-'}  last update {age}")
  flags = [k for k in ("traceback", "nan") if t[k]]
  if flags:
    lines.append("PROBLEMS: " + ", ".join(flags))
  armed = [r for r in s["rules"] if not r.get("fired")]
  if armed:
    lines.append("alerts armed: " + ", ".join(
      f"iter {r['at']}" if r["kind"] == "iter" else f"{r['key']} {r['op']} {r['value']:g}" for r in armed))
  return "\n".join(lines)


def cmd_status(a):
  s = call("/api/status")
  print(json.dumps(s, indent=2) if a.json else status_text(s))


def cmd_connect(a):
  call("/api/connect", {"ssh": a.ssh})
  for _ in range(40):
    time.sleep(2)
    s = call("/api/status")
    if s["conn"]["status"] in ("connected", "failed"):
      break
  print(status_text(s))
  sys.exit(0 if s["conn"]["status"] == "connected" else 1)


def cmd_run(a):
  e = call("/api/term/run", {"cmd": a.command, "who": a.who, "wait": not a.bg, "timeout": a.timeout},
           timeout=a.timeout + 30)
  if e.get("running"):
    print(e.get("output", ""))
    print(f"[still running as console entry {e['id']}; read it later with: vt.py out {e['id']}]")
    return
  print(e.get("output", ""))
  if e.get("exit"):
    print(f"[exit code {e['exit']}]")
  sys.exit(0 if e.get("exit") in (0, None) else 1)


def cmd_out(a):
  e = call(f"/api/term/entry?id={a.id}")
  print(e.get("output", ""))
  print(f"[{'running' if e['running'] else 'exit code ' + str(e['exit'])}]")


def cmd_say(a):
  call("/api/term/note", {"who": a.who, "text": a.text})


def cmd_metrics(a):
  snap = call("/api/snapshot")
  rows = snap["rows"]
  if not rows:
    sys.exit("No iterations have been read yet.")
  keys = a.keys.split(",") if a.keys else None
  if a.list:
    for k, v in sorted(rows[-1]["m"].items()):
      print(f"{k}: {fmt(v)}")
    return
  if not keys:
    want = ("Mean reward", "Mean episode length", "Mean action std", "Mean value loss")
    keys = [k for k in want if k in rows[-1]["m"]] or list(rows[-1]["m"])[:5]
  keys = [k.strip() for k in keys]
  sel = [r for r in rows if r["it"] % a.every == 0 or r is rows[-1]][-a.last:]
  width = [max(len(k), 10) for k in keys]
  print(f"{'iter':>6}  " + "  ".join(f"{k:>{w}}" for k, w in zip(keys, width)))
  for r in sel:
    print(f"{r['it']:>6}  " + "  ".join(f"{fmt(r['m'].get(k)) if k in r['m'] else '-':>{w}}" for k, w in zip(keys, width)))


def cmd_log(a):
  print("\n".join(call(f"/api/log?n={a.n}")["lines"]))


def cmd_wait(a):
  """Block until an iteration is reached. Exit 0 reached, 2 run ended or crashed, 3 timed out."""
  t0, dead = time.time(), 0
  while True:
    s = call("/api/status")
    t = s["train"]
    if t["it"] is not None and t["it"] >= a.iter:
      print(f"REACHED iteration {a.iter}\n" + status_text(s))
      sys.exit(0)
    if t["traceback"]:
      print("CRASHED: traceback in the training log\n" + status_text(s))
      sys.exit(2)
    idle = s["conn"]["status"] == "connected" and not t["alive"] and not t["catching_up"]
    dead = dead + 1 if idle else 0
    if dead >= 4:
      print(f"ENDED before iteration {a.iter}\n" + status_text(s))
      sys.exit(2)
    if a.timeout and time.time() - t0 > a.timeout:
      print(f"TIMED OUT waiting for iteration {a.iter}\n" + status_text(s))
      sys.exit(3)
    time.sleep(5)


def cmd_alert(a):
  if a.action == "list":
    for r in call("/api/status")["rules"]:
      what = f"iteration {r['at']}" if r["kind"] == "iter" else f"{r['key']} {r['op']} {r['value']:g}"
      print(f"{r['id']:>4}  {what:<40} by {r['by']:<8} {'fired' if r.get('fired') else 'armed'}")
  elif a.action == "add":
    for v in a.values:
      call("/api/rules/add", {"kind": "iter", "at": int(v), "who": a.who})
      print(f"alert armed at iteration {v}")
  elif a.action == "metric":
    key, op, value = a.values
    call("/api/rules/add", {"kind": "metric", "key": key, "op": op, "value": float(value), "who": a.who})
    print(f"alert armed: {key} {op} {value}")
  elif a.action == "rm":
    for v in a.values:
      call("/api/rules/remove", {"id": v})


def cmd_events(a):
  for e in call("/api/snapshot")["events"][-a.n:]:
    print(f"{time.strftime('%H:%M:%S', time.localtime(e['t']))}  {e['level']:<5} {e['title']}  {e['body']}")


def cmd_ls(a):
  res = call("/api/files?path=" + urllib.parse.quote(a.path))
  print(res["path"])
  for e in res["entries"]:
    print(f"{'d' if e['dir'] else '-'} {e['size']:>12}  {time.strftime('%m-%d %H:%M', time.localtime(e['mtime']))}  {e['name']}")


def cmd_download(a):
  res = call("/api/download", {"remote": a.remote, "local_dir": a.local_dir, "rename": a.rename or "", "who": a.who},
             timeout=900)
  print(f"saved {res['local']}" + (f" ({res['bytes']} bytes)" if res["bytes"] is not None else ""))


def cmd_sync(a):
  if a.dry:
    res = call("/api/sync/preview", timeout=120)
    for i in res["items"]:
      if i["status"] != "same":
        print(f"{i['status']:>8}  {i['path']}")
    n = sum(i["status"] in ("new", "changed") for i in res["items"])
    eol = sum(i["status"] == "eol" for i in res["items"])
    print(f"{n} file(s) would be uploaded to {res['remote_dir']}"
          + (f"; {eol} more differ only in line endings (eol) and are skipped" if eol else ""))
    return
  res = call("/api/sync", {"who": a.who}, timeout=600)
  for f in res["uploaded"]:
    print("uploaded", f)
  print(f"{len(res['uploaded'])} file(s) uploaded to {res['remote_dir']}")


def main() -> None:
  ap = argparse.ArgumentParser(prog="vt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--who", default="ai", help="name shown next to what you do in the app (default: ai)")
  sub = ap.add_subparsers(dest="cmd", required=True)

  p = sub.add_parser("status", help="connection and training status")
  p.add_argument("--json", action="store_true")
  p.set_defaults(fn=cmd_status)
  p = sub.add_parser("connect", help='connect with a pasted ssh command: vt connect "ssh -p 123 root@1.2.3.4"')
  p.add_argument("ssh")
  p.set_defaults(fn=cmd_connect)
  p = sub.add_parser("run", help="run a command on the remote, in the shared console")
  p.add_argument("command")
  p.add_argument("--timeout", type=float, default=120, help="seconds to wait for it to finish (default 120)")
  p.add_argument("--bg", action="store_true", help="do not wait for it")
  p.set_defaults(fn=cmd_run)
  p = sub.add_parser("out", help="output of an earlier console entry")
  p.add_argument("id", type=int)
  p.set_defaults(fn=cmd_out)
  p = sub.add_parser("say", help="leave a note in the shared console")
  p.add_argument("text")
  p.set_defaults(fn=cmd_say)
  p = sub.add_parser("metrics", help="training metrics table")
  p.add_argument("--keys", help="comma-separated metric names (see --list)")
  p.add_argument("--every", type=int, default=100, help="show every Nth iteration (default 100)")
  p.add_argument("--last", type=int, default=40, help="at most this many rows")
  p.add_argument("--list", action="store_true", help="list every metric with its latest value")
  p.set_defaults(fn=cmd_metrics)
  p = sub.add_parser("log", help="tail of the raw training log")
  p.add_argument("-n", type=int, default=40)
  p.set_defaults(fn=cmd_log)
  p = sub.add_parser("wait", help="block until an iteration is reached (exit 0), the run ends (2) or time runs out (3)")
  p.add_argument("--iter", type=int, required=True)
  p.add_argument("--timeout", type=float, default=0, help="seconds; 0 waits forever")
  p.set_defaults(fn=cmd_wait)
  p = sub.add_parser("alert", help="alerts: list | add ITER... | metric NAME '<'|'>' VALUE | rm ID...")
  p.add_argument("action", choices=["list", "add", "metric", "rm"])
  p.add_argument("values", nargs="*")
  p.set_defaults(fn=cmd_alert)
  p = sub.add_parser("events", help="recent alerts and events")
  p.add_argument("-n", type=int, default=20)
  p.set_defaults(fn=cmd_events)
  p = sub.add_parser("ls", help="list a remote folder")
  p.add_argument("path")
  p.set_defaults(fn=cmd_ls)
  p = sub.add_parser("download", help="copy a remote file or folder to this computer")
  p.add_argument("remote")
  p.add_argument("local_dir", help="local folder; relative paths start at the repo root")
  p.add_argument("--rename", help="save a file under this name")
  p.set_defaults(fn=cmd_download)
  p = sub.add_parser("sync", help="upload project files that differ from the remote copy")
  p.add_argument("--dry", action="store_true", help="only list what would be uploaded")
  p.set_defaults(fn=cmd_sync)

  a = ap.parse_args()
  a.fn(a)


if __name__ == "__main__":
  main()
