#!/usr/bin/env python3
"""Vast remote: a local web app that drives a Vast.ai box through the system ssh client.

Run:  python3 vastai-tool/server.py       (then open http://127.0.0.1:8765)
      (on Windows the command is `python`; start.sh and start.bat do the same)
Standard library only. Everything the browser or the vt.py CLI does goes through
this process, so a person and an AI agent share one console, one set of alerts
and one view of the training run.
"""

from __future__ import annotations

import argparse
import base64
import codecs
import fnmatch
import hashlib
import io
import json
import os
import queue
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, urlparse

TOOL = Path(__file__).resolve().parent
REPO = TOOL.parent
DATA = TOOL / "data"
STATIC = TOOL / "static"
WINDOWS = os.name == "nt"
PY = "python" if WINDOWS else "python3"  # how the interpreter is usually called here
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
POLL_S = 4.0
TOKEN = secrets.token_urlsafe(24)
LOCK = threading.RLock()

DEFAULTS = {
  "ssh": "",
  "project_dir": "/workspace/p2",
  "log_path": "",
  "tmux_session": "",
  "auto_follow": True,  # switch to a newly started run when the watched one is not alive
  "download_dir": "vastai-tool/downloads",
  "sync_paths": ["src", "pyproject.toml"],
  "sync_exclude": ["*.pt", "*.pth", "*.pyc", "*/__pycache__/*", "*.onnx", "*.mp4"],
  "launch": {
    "session": "train",
    "log": "/workspace/train.log",
    "command": "cd /workspace/p2 && PYTHONWARNINGS=ignore .venv/bin/train P2-lay-stand "
               "--env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name myrun",
  },
  "rules": [],
}


def load_config() -> dict:
  cfg = json.loads(json.dumps(DEFAULTS))
  try:
    cfg.update(json.loads((DATA / "config.json").read_text(encoding="utf-8")))
  except (OSError, ValueError):
    pass
  return cfg


def save_config() -> None:
  DATA.mkdir(mode=0o700, exist_ok=True)
  tmp = DATA / "config.json.tmp"
  tmp.write_text(json.dumps(CFG, indent=2), encoding="utf-8")
  tmp.replace(DATA / "config.json")


CFG = load_config()


def shq(s: str) -> str:
  """Single-quote a string for a POSIX shell."""
  return "'" + s.replace("'", "'\\''") + "'"


# ----------------------------------------------------------------------------- live updates

class Hub:
  """Fan-out of server events to every open browser tab (server-sent events)."""

  def __init__(self):
    self.subs: set[queue.Queue] = set()
    self.lock = threading.Lock()

  def subscribe(self) -> queue.Queue:
    q: queue.Queue = queue.Queue(maxsize=5000)
    with self.lock:
      self.subs.add(q)
    return q

  def unsubscribe(self, q: queue.Queue) -> None:
    with self.lock:
      self.subs.discard(q)

  def publish(self, kind: str, data) -> None:
    msg = (kind, json.dumps(data, separators=(",", ":")))
    with self.lock:
      subs = list(self.subs)
    for q in subs:
      try:
        q.put_nowait(msg)
      except queue.Full:
        pass


HUB = Hub()
EVENTS: deque = deque(maxlen=300)
_event_seq = 0


def emit(level: str, title: str, body: str = "", notify: bool = False, who: str = "system") -> None:
  """Record something worth telling the operators. notify=True also raises a desktop alert."""
  global _event_seq
  with LOCK:
    _event_seq += 1
    ev = {"id": _event_seq, "t": time.time(), "level": level, "title": title, "body": body,
          "notify": notify, "who": who}
    EVENTS.append(ev)
  HUB.publish("event", ev)


# ----------------------------------------------------------------------------- ssh

ARG_FLAGS = set("BbcDEeFIiJLlmOoPpQRSWw")
KEEP_FLAGS = {"-p", "-i", "-o", "-J", "-l", "-F"}


class SshTarget:
  """Parses a pasted `ssh ...` command and runs scripts on that host."""

  def __init__(self, command: str):
    self.command = command.strip()
    # Windows key paths are full of backslashes; on Linux a backslash is a normal shell escape.
    toks = shlex.split(self.command.replace("\\", "\\\\") if WINDOWS else self.command)
    if toks and toks[0].lower() in ("ssh", "ssh.exe"):
      toks = toks[1:]
    self.opts: list[str] = []
    self.forwards: list[str] = []
    self.dest = None
    self.port = "22"
    i = 0
    while i < len(toks):
      t = toks[i]
      if t.startswith("-") and len(t) >= 2:
        flag = t[:2]
        if flag[1] in ARG_FLAGS:
          inline = t[2:]
          val = inline or (toks[i + 1] if i + 1 < len(toks) else "")
          i += 1 if inline else 2
          if flag == "-L":
            self.forwards.append(val)
          elif flag in KEEP_FLAGS:
            if flag in ("-i", "-F"):  # no shell runs this, so expand ~ ourselves
              val = os.path.expanduser(val)
            self.opts += [flag, val]
            if flag == "-p":
              self.port = val
        else:
          i += 1
        continue
      if self.dest is None:
        self.dest = t
      i += 1
    if not self.dest:
      raise ValueError("No host found. Paste the full command, for example: ssh -p 12345 root@1.2.3.4")
    self.exe = shutil.which("ssh")
    if not self.exe:
      raise ValueError("The OpenSSH client (ssh) is not installed or not on PATH."
                       + ("" if WINDOWS else " On Ubuntu: sudo apt install openssh-client"))
    self.label = f"{self.dest}:{self.port}"

  def base(self) -> list[str]:
    return [self.exe, *self.opts,
            "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "LogLevel=ERROR", self.dest]

  def argv(self, script: str, feed_stdin: bool = False) -> list[str]:
    """Remote command with no quoting hazards: the script travels as base64."""
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    if len(b64) > 28000:
      raise ValueError("That command is too long to send in one go.")
    f = "/tmp/.vt_$$.sh"
    redir = "" if feed_stdin else " </dev/null"
    return self.base() + [f"echo {b64} | base64 -d > {f}; bash {f}{redir}; r=$?; rm -f {f}; exit $r"]

  def run(self, script: str, timeout: float = 30, stdin_data: bytes | None = None):
    kw = {"input": stdin_data} if stdin_data is not None else {"stdin": subprocess.DEVNULL}
    p = subprocess.run(self.argv(script, stdin_data is not None), capture_output=True,
                       timeout=timeout, creationflags=NOWIN, **kw)
    return p.returncode, p.stdout, p.stderr.decode("utf-8", "replace").strip()

  def popen(self, script: str, feed_stdin: bool = False, merge_err: bool = True) -> subprocess.Popen:
    return subprocess.Popen(
      self.argv(script, feed_stdin), bufsize=0,
      stdin=subprocess.PIPE if feed_stdin else subprocess.DEVNULL,
      stdout=subprocess.PIPE, stderr=subprocess.STDOUT if merge_err else subprocess.PIPE,
      creationflags=NOWIN)


def run_text(script: str, timeout: float = 30) -> str:
  """Run a script on the connected host and return stdout, raising on failure."""
  t = MON.target
  if t is None:
    raise RuntimeError("Not connected. Paste an ssh command and connect first.")
  rc, out, err = t.run(script, timeout=timeout)
  if rc == 255:
    raise RuntimeError(err or "ssh could not reach the host.")
  return out.decode("utf-8", "replace")


# ----------------------------------------------------------------------------- training monitor

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
HEADER = re.compile(r"Learning iteration (\d+)/(\d+)")
KV = re.compile(r"^\s*([^:\n]{1,80}?):\s+(\S.*?)\s*$")
NUM = re.compile(r"^[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+|nan|inf)$", re.I)

DISCOVER = r'''
for f in $(find /workspace /root -maxdepth 4 -name "*.log" -size +1k -mtime -14 2>/dev/null | head -300); do
  if grep -q -m1 "Learning iteration" "$f" 2>/dev/null; then echo "$(stat -c '%Y %s' "$f") $f"; fi
done | sort -rn | head -12
'''


def poll_script(log: str) -> str:
  """Health check only (GPU, tmux, disk, log size). The log text itself comes from follow_script."""
  s = [
    'echo "@@HOST@@$(hostname)"',
    'echo "@@NOW@@$(date +%s)"',
    'echo "@@GPU@@"; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu'
    ' --format=csv,noheader,nounits 2>/dev/null',
    'echo "@@TMUX@@"; tmux ls -F "#{session_name}" 2>/dev/null',
    'echo "@@DISK@@"; df -h --output=avail,pcent /workspace 2>/dev/null | tail -1',
  ]
  if log:
    s.append(f'L={shq(log)}; if [ -f "$L" ]; then echo "@@SIZE@@$(stat -c %s "$L")"; else echo "@@SIZE@@-1"; fi')
  else:
    s.append('echo "@@SIZE@@-1"')
  s.append('echo "@@END@@"')
  return "\n".join(s) + "\n"


def follow_script(log: str, offset: int) -> str:
  """Stream the log from a byte offset for as long as the ssh connection lives. `cat` waits
  on the connection's stdin, so the remote tail is cleaned up when the local side goes away."""
  return (f"tail -c +{offset + 1} -F {shq(log)} 2>/dev/null &\nT=$!\ncat >/dev/null\nkill $T 2>/dev/null\n")


# Which tmux session is writing a given log: pane pids, then every process with its parent.
SESSIONS = "tmux list-panes -a -F '#{session_name} #{pane_pid}' 2>/dev/null\necho @@PS@@\nps -eo pid=,ppid=,args=\n"


def forget_fired_iteration_alerts() -> None:
  """Iteration alerts that already fired belong to the previous run. Call with LOCK held."""
  CFG["rules"] = [r for r in CFG["rules"] if not (r["kind"] == "iter" and r.get("fired"))]


class Monitor(threading.Thread):
  """Keeps the connection alive and follows the training log."""

  def __init__(self):
    super().__init__(daemon=True)
    self.wake = threading.Event()
    self.target: SshTarget | None = None
    self.want = False
    self.status = "idle"  # idle | connecting | connected | reconnecting | failed
    self.attempt = 0
    self.fails = 0
    self.error = ""
    self.host = ""
    self.gpu: list[dict] = []
    self.tmux: list[str] = []
    self.disk = ""
    self.tunnels: list[dict] = []
    self.tunnel_procs: list[subprocess.Popen] = []
    self.follow_proc: subprocess.Popen | None = None
    self.remote_now = 0
    self._last_scan = 0.0
    self._last_pub = 0.0
    self._pub_timer = False
    self.gen = 0
    self.delay = POLL_S
    self.reset_training()

  # -- training state
  def reset_training(self) -> None:
    with LOCK:
      self.gen += 1
      self.offset = 0
      self.log_size = -1
      self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
      self.buf = ""
      self.rows: dict[int, dict] = {}
      self.total = None
      self.info: dict[str, str] = {}
      self.last_it = None
      self.last_row_t = 0.0
      self.last_growth_t = 0.0
      self.log_found = False
      self.tail: deque = deque(maxlen=400)
      self.traceback = False
      self.nan = False
      self.alive = False
      self.was_alive = False
      self.stall_told = False
      self.end_told = False
    self.stop_follow()  # the follower restarts from byte 0 on its own
    HUB.publish("reset", {})
    self.wake.set()

  def stop_follow(self) -> None:
    p = self.follow_proc
    if p is not None:
      try:
        p.terminate()
      except OSError:
        pass

  def connect(self, command: str) -> None:
    target = SshTarget(command)
    with LOCK:
      self.stop_tunnels()
      self.target = target
      self.want = True
      self.status = "connecting"
      self.attempt = 0
      self.fails = 0
      self.error = ""
      CFG["ssh"] = target.command
      save_config()
    self.reset_training()
    publish_state()
    self.wake.set()

  def disconnect(self) -> None:
    with LOCK:
      self.want = False
      self.status = "idle"
      self.error = ""
      self.stop_tunnels()
    self.stop_follow()
    publish_state()

  # -- port forwards from -L in the pasted command
  def start_tunnels(self) -> None:
    self.stop_tunnels()
    t = self.target
    for spec in t.forwards:
      port = spec.split(":")[0] if spec.count(":") == 2 else spec.split(":")[1]
      argv = t.base()[:-1] + ["-o", "ExitOnForwardFailure=yes", "-N", "-L", spec, t.dest]
      p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, creationflags=NOWIN)
      time.sleep(1.5)
      info = {"spec": spec, "port": port, "ok": p.poll() is None, "error": ""}
      if not info["ok"]:
        err = p.stderr.read().decode("utf-8", "replace").strip()
        info["error"] = ("Local port already in use (another ssh session is probably forwarding it)."
                         if "ddress already in use" in err or "cannot listen" in err.lower() else err[-200:])
      else:
        self.tunnel_procs.append(p)
      self.tunnels.append(info)

  def stop_tunnels(self) -> None:
    for p in self.tunnel_procs:
      try:
        p.terminate()
      except OSError:
        pass
    self.tunnel_procs, self.tunnels = [], []

  # -- live log stream
  def catching_up(self) -> bool:
    return self.log_size > 0 and self.log_size - self.offset > 300_000

  def publish_soon(self) -> None:
    """Push state to the browsers now, or shortly if one was just sent (at most ~4 per second)."""
    with LOCK:
      wait = 0.25 - (time.time() - self._last_pub)
      if wait > 0:
        if not self._pub_timer:
          self._pub_timer = True
          timer = threading.Timer(wait, self._publish_late)
          timer.daemon = True
          timer.start()
        return
      self._last_pub = time.time()
    publish_state()

  def _publish_late(self) -> None:
    with LOCK:
      self._pub_timer = False
      self._last_pub = time.time()
    publish_state()

  def _follow_loop(self) -> None:
    """Second thread: one long-lived ssh running `tail -F`, so every iteration is parsed and
    shown the moment the trainer logs it instead of on the next health poll."""
    while True:
      target, log, gen = self.target, CFG["log_path"], self.gen
      if not (self.want and target is not None and log and self.status == "connected" and self.log_found):
        time.sleep(0.5)
        continue
      p = None
      try:
        with LOCK:
          if gen != self.gen:
            continue
          offset = self.offset
        p = target.popen(follow_script(log, offset), feed_stdin=True, merge_err=False)
        self.follow_proc = p
        while True:
          data = p.stdout.read(65536)
          if not data:
            break
          with LOCK:
            if gen != self.gen or target is not self.target or log != CFG["log_path"]:
              break
            self.offset += len(data)
            self.last_growth_t = time.time()
            changed = self.ingest(self.decoder.decode(data))
          if changed:
            HUB.publish("rows", changed)
            if not self.catching_up():
              self.check_rules()
            self.publish_soon()
      except Exception:
        pass
      finally:
        self.follow_proc = None
        if p is not None:
          try:
            p.kill()
          except OSError:
            pass
      time.sleep(1.0)

  # -- main loop
  def run(self) -> None:
    threading.Thread(target=self._follow_loop, daemon=True).start()
    while True:
      self.wake.wait(timeout=self.delay)
      self.wake.clear()
      if not self.want or self.target is None:
        self.delay = POLL_S
        continue
      try:
        self.poll_once()
      except Exception as exc:  # keep the loop alive whatever happens
        self.on_failure(f"{type(exc).__name__}: {exc}")
      publish_state()

  def on_failure(self, msg: str) -> None:
    with LOCK:
      self.error = msg.splitlines()[-1][:300] if msg else "ssh failed"
      if self.status == "connected":
        self.fails += 1
        if self.fails >= 3:
          self.status = "reconnecting"
          self.attempt = 0
          emit("warn", "Connection lost", f"{self.target.label}: {self.error}. Retrying.", notify=True)
        self.delay = POLL_S
        return
      self.attempt += 1
      if self.status == "connecting" and self.attempt >= 40:
        self.status = "failed"
        self.want = False
        emit("bad", "Could not connect", f"{self.target.label}: {self.error}", notify=True)
      self.delay = min(3 + self.attempt, 15)

  def poll_once(self) -> None:
    target, gen = self.target, self.gen
    log, offset = CFG["log_path"], self.offset  # offset read before the call, so it is never past the size
    try:
      rc, out, err = target.run(poll_script(log), timeout=40)
    except subprocess.TimeoutExpired:
      return self.on_failure("ssh timed out")
    head = out.decode("utf-8", "replace")
    if rc == 255 or "@@END@@" not in head:
      return self.on_failure(err or "ssh failed")
    if target is not self.target:
      return
    first = self.status != "connected"
    with LOCK:
      if first:
        was = self.status
        self.status, self.fails, self.attempt, self.error = "connected", 0, 0, ""
        emit("good", "Connection restored" if was == "reconnecting" else "Connected", target.label)
      self.fails = 0
      size = self.parse_head(head)
    if first:
      if target.forwards:
        self.start_tunnels()
      if not CFG["log_path"]:
        self.autodiscover()
        return
    self.delay = POLL_S
    if gen != self.gen or log != CFG["log_path"]:
      return
    with LOCK:
      now = time.time()
      self.log_found = size >= 0
      self.log_size = size
      if size >= 0 and size < offset:  # log was replaced: start over
        threading.Thread(target=self.reset_training, daemon=True).start()
        return
      session = CFG["tmux_session"]
      self.alive = (session in self.tmux) if session else (self.log_found and now - self.last_growth_t < 90)
      alive, caught_up = self.alive, not self.catching_up()
    if caught_up:
      self.check_rules()
    if not alive and CFG.get("auto_follow", True) and now - self._last_scan > 20:
      self._last_scan = now
      self.autofollow()

  def session_for(self, log: str) -> str:
    """Name of the tmux session whose processes write to this log ('' when unsure)."""
    try:
      panes_txt, _, ps_txt = run_text(SESSIONS, timeout=30).partition("@@PS@@")
    except Exception:
      return ""
    panes, parent, hits = {}, {}, []
    for line in panes_txt.splitlines():
      p = line.rsplit(None, 1)
      if len(p) == 2 and p[1].isdigit():
        panes[int(p[1])] = p[0]
    for line in ps_txt.splitlines():
      p = line.split(None, 2)
      if len(p) >= 2 and p[0].isdigit() and p[1].isdigit():
        parent[int(p[0])] = int(p[1])
        if len(p) == 3 and log in p[2]:
          hits.append(int(p[0]))
    for pid in hits:
      for _ in range(40):
        if pid in panes:
          return panes[pid]
        pid = parent.get(pid, 0)
        if pid <= 1:
          break
    names = sorted(set(panes.values()))
    return names[0] if len(names) == 1 else ""

  def autofollow(self) -> None:
    """The watched run is not alive. If a training log is being written right now, follow it:
    a different log means a new run was started outside this app."""
    try:
      logs = discover()
    except Exception:
      return
    now = self.remote_now or time.time()
    live = [entry["path"] for entry in logs if now - entry["mtime"] < 60]
    if not live:
      return
    cur = CFG["log_path"]
    new = cur if cur in live else live[0]
    session = self.session_for(new)
    if new == cur:  # same log, but it is running in another tmux session than the one saved
      if session != CFG["tmux_session"]:
        with LOCK:
          CFG["tmux_session"] = session
          save_config()
      return
    with LOCK:
      CFG["log_path"], CFG["tmux_session"] = new, session
      forget_fired_iteration_alerts()
      save_config()
    emit("info", "Now watching a new run", new + (f" in tmux {session}" if session else ""), notify=True)
    self.reset_training()

  def parse_head(self, head: str) -> int:
    section, size = None, -1
    gpu, tmux = [], []
    for line in head.splitlines():
      if line.startswith("@@HOST@@"):
        self.host = line[8:].strip()
      elif line.startswith("@@NOW@@"):
        self.remote_now = int(line[7:].strip() or 0) if line[7:].strip().isdigit() else 0
      elif line.startswith("@@SIZE@@"):
        try:
          size = int(line[8:].strip())
        except ValueError:
          size = -1
      elif line.startswith("@@"):
        section = line.strip("@\n")
      elif section == "GPU" and line.strip():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 5:
          gpu.append({"name": p[0], "mem_used": p[1], "mem_total": p[2], "util": p[3], "temp": p[4]})
      elif section == "TMUX" and line.strip():
        tmux.append(line.strip())
      elif section == "DISK" and line.strip():
        self.disk = " ".join(line.split())
    self.gpu, self.tmux = gpu, tmux
    return size

  def autodiscover(self) -> None:
    try:
      logs = discover()
    except Exception:
      return
    with LOCK:
      if logs and not CFG["log_path"]:
        CFG["log_path"] = logs[0]["path"]
        if not CFG["tmux_session"] and len(self.tmux) == 1:
          CFG["tmux_session"] = self.tmux[0]
        save_config()
        emit("info", "Watching a training log", CFG["log_path"])
    self.reset_training()

  def ingest(self, text: str) -> list[dict]:
    """Parse new log text into per-iteration rows. Returns the rows that changed."""
    text = ANSI.sub("", text).replace("\r\n", "\n")
    for line in text.split("\n"):
      if line.strip():
        self.tail.append(line[:400])
    if "Traceback (most recent call last)" in text:
      self.traceback = True
    self.buf += text
    heads = list(HEADER.finditer(self.buf))
    if not heads:
      self.buf = self.buf[-4000:]
      return []
    changed = []
    for j, m in enumerate(heads):
      end = heads[j + 1].start() if j + 1 < len(heads) else len(self.buf)
      it, total = int(m.group(1)), int(m.group(2))
      if self.last_it is not None and it < self.last_it:  # a new run was appended to the same log
        self.rows.clear()
        self.traceback = self.nan = self.end_told = False
        HUB.publish("reset", {})
      metrics, info = {}, {}
      for line in self.buf[m.end():end].split("\n"):
        kv = KV.match(line)
        if not kv:
          continue
        key, val = kv.group(1).strip(), kv.group(2)
        tok = val.split()[0]
        if NUM.match(tok):
          v = float(tok)
          if v != v or v in (float("inf"), float("-inf")):
            metrics[key] = None
            self.nan = True
          else:
            metrics[key] = v
        else:
          info[key] = val
        if key == "ETA":
          break
      row = {"it": it, "m": metrics}
      if self.rows.get(it) != row:
        self.rows[it] = row
        changed.append(row)
        if self.last_it is None or it > self.last_it:
          self.last_row_t = time.time()
          self.stall_told = False
      self.last_it, self.total = it, total
      self.info.update(info)
    self.buf = self.buf[heads[-1].start():]
    if len(self.buf) > 100_000:
      self.buf = self.buf[-4000:]
    return changed

  def finished(self) -> bool:
    return self.last_it is not None and self.total is not None and self.last_it >= self.total - 1

  def check_rules(self) -> None:
    fired = []
    with LOCK:
      it = self.last_it
      latest = self.rows.get(it, {}).get("m", {}) if it is not None else {}
      for r in CFG["rules"]:
        if r.get("fired") or it is None:
          continue
        if r["kind"] == "iter" and it >= r["at"]:
          fired.append((r, f"Iteration {r['at']} reached", f"Training is at iteration {it} of {self.total}."))
        elif r["kind"] == "metric":
          v = latest.get(r["key"])
          if v is not None and ((r["op"] == "<" and v < r["value"]) or (r["op"] == ">" and v > r["value"])):
            fired.append((r, f"{r['key']} {r['op']} {r['value']:g}", f"It is {v:g} at iteration {it}."))
      for r, _, _ in fired:
        r["fired"] = {"t": time.time(), "it": it}
      if fired:
        save_config()
      builtin = []
      if self.traceback and not getattr(self, "_tb_told", False):
        builtin.append(("bad", "Training crashed", "A Python traceback appeared in the log."))
      self._tb_told = self.traceback
      if self.nan and not getattr(self, "_nan_told", False):
        builtin.append(("bad", "NaN in the training metrics", f"First seen near iteration {it}."))
      self._nan_told = self.nan
      if self.was_alive and not self.alive and not self.end_told and it is not None:
        self.end_told = True
        if self.finished():
          builtin.append(("good", "Training finished", f"Reached iteration {it} of {self.total}."))
        else:
          builtin.append(("bad", "Training stopped early", f"The run ended at iteration {it} of {self.total}."))
      if self.alive:
        self.end_told = False
        if (it is not None and not self.finished() and not self.stall_told
            and self.last_row_t and time.time() - self.last_row_t > 300):
          self.stall_told = True
          builtin.append(("warn", "Training looks stalled", f"No new iteration for 5 minutes (last: {it})."))
      self.was_alive = self.alive
    for r, title, body in fired:
      emit("alert", title, body, notify=True, who=r.get("by", "you"))
    for level, title, body in builtin:
      emit(level, title, body, notify=True)

  def state(self) -> dict:
    with LOCK:
      t = self.target
      return {
        "conn": {"status": self.status, "attempt": self.attempt, "error": self.error,
                 "label": t.label if t else "", "host": self.host, "gpu": self.gpu, "tmux": self.tmux,
                 "disk": self.disk, "tunnels": self.tunnels},
        "train": {"log_found": self.log_found, "alive": self.alive, "it": self.last_it, "total": self.total,
                  "eta": self.info.get("ETA", ""), "elapsed": self.info.get("Time elapsed", ""),
                  "last_row_t": self.last_row_t, "traceback": self.traceback, "nan": self.nan,
                  "finished": self.finished(), "catching_up": self.catching_up()},
        "config": {k: CFG[k] for k in ("ssh", "project_dir", "log_path", "tmux_session", "download_dir",
                                       "sync_paths", "launch", "auto_follow")},
        "rules": CFG["rules"],
        "cwd": TERM.cwd,
        "now": time.time(),
      }


def publish_state() -> None:
  HUB.publish("state", MON.state())


def discover() -> list[dict]:
  logs = []
  for line in run_text(DISCOVER, timeout=40).splitlines():
    p = line.split(None, 2)
    if len(p) == 3 and p[0].isdigit():
      logs.append({"mtime": int(p[0]), "size": int(p[1]), "path": p[2]})
  return logs


# ----------------------------------------------------------------------------- shared console

class Terminal:
  """One console for every operator. Each command is its own ssh call; the working
  directory carries over between commands. No TTY, so full-screen programs won't work."""

  def __init__(self):
    self.entries: deque = deque(maxlen=300)
    self.by_id: dict[int, dict] = {}
    self.done: dict[int, threading.Event] = {}
    self.procs: dict[int, subprocess.Popen] = {}
    self.seq = 0
    self.cwd = "~"

  def _new(self, kind: str, who: str, text: str) -> dict:
    with LOCK:
      self.seq += 1
      e = {"id": self.seq, "kind": kind, "who": who or "you", "text": text, "t": time.time(),
           "cwd": self.cwd, "output": "", "exit": None, "running": kind == "cmd", "dur": None}
      if len(self.entries) == self.entries.maxlen:
        old = self.entries[0]
        self.by_id.pop(old["id"], None)
        self.done.pop(old["id"], None)
      self.entries.append(e)
      self.by_id[e["id"]] = e
    return e

  def note(self, who: str, text: str) -> dict:
    e = self._new("note", who, text)
    HUB.publish("term", e)
    return e

  def run(self, who: str, cmd: str) -> dict:
    target = MON.target
    if target is None or MON.status not in ("connected", "reconnecting"):
      raise RuntimeError("Not connected. Paste an ssh command and connect first.")
    cwd = self.cwd
    script = (f"echo @@VT_PID@@$$\ncd {cwd if cwd == '~' else shq(cwd)} 2>/dev/null || cd ~\n{cmd}\n"
              "__vt_rc=$?\nprintf '\\n@@VT_CWD@@%s\\n' \"$PWD\"\nexit $__vt_rc\n")
    argv_ok = target.argv(script)  # raises early when the command is too long
    del argv_ok
    e = self._new("cmd", who, cmd)
    self.done[e["id"]] = threading.Event()
    HUB.publish("term", e)
    threading.Thread(target=self._pump, args=(target, e, script), daemon=True).start()
    return e

  def _pump(self, target: SshTarget, e: dict, script: str) -> None:
    eid, t0 = e["id"], time.time()
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""
    try:
      p = target.popen(script)
      self.procs[eid] = p

      def push(text: str) -> None:
        if not text:
          return
        with LOCK:
          e["output"] += text
          if len(e["output"]) > 400_000:
            e["output"] = "[earlier output trimmed]\n" + e["output"][-300_000:]
        HUB.publish("chunk", {"id": eid, "text": text})

      while True:
        data = p.stdout.read(4096)
        if not data:
          break
        pending += ANSI.sub("", dec.decode(data)).replace("\r\n", "\n")
        out = []
        while True:
          nl = pending.find("\n")
          if nl < 0:
            break
          line, pending = pending[:nl + 1], pending[nl + 1:]
          if line.startswith("@@VT_PID@@"):
            e["pid"] = line[10:].strip()
          elif line.startswith("@@VT_CWD@@"):
            with LOCK:
              self.cwd = line[10:].strip() or self.cwd
          else:
            out.append(line)
        if pending and not ("@@VT_".startswith(pending[:5]) or pending.startswith("@@VT_")):
          out.append(pending)
          pending = ""
        push("".join(out))
      push(pending if not pending.startswith("@@VT_") else "")
      rc = p.wait()
    except Exception as exc:
      rc = -1
      with LOCK:
        e["output"] += f"\n[could not run: {exc}]"
    with LOCK:
      e["output"] = e["output"].rstrip("\n")
      e["exit"], e["running"], e["dur"] = rc, False, round(time.time() - t0, 1)
      self.procs.pop(eid, None)
    HUB.publish("term", e)
    HUB.publish("cwd", {"cwd": self.cwd})
    ev = self.done.get(eid)
    if ev:
      ev.set()

  def kill(self, eid: int) -> None:
    e, p = self.by_id.get(eid), self.procs.get(eid)
    if not e or not p:
      return
    pid = e.get("pid")
    if pid and pid.isdigit() and MON.target:
      try:
        MON.target.run(f"pkill -TERM -P {pid}; kill -TERM {pid}", timeout=15)
      except Exception:
        pass
    try:
      p.terminate()
    except OSError:
      pass


# ----------------------------------------------------------------------------- files

def list_remote(path: str) -> dict:
  out = run_text(f"cd {shq(path) if path and path != '~' else '~'} 2>/dev/null || {{ echo @@VT_NODIR@@; exit 0; }}\n"
                 "pwd\nls -lAL --time-style=+%s 2>/dev/null\n", timeout=30)
  lines = out.splitlines()
  if not lines or lines[0].startswith("@@VT_NODIR@@"):
    raise RuntimeError(f"No such folder on the remote: {path}")
  entries = []
  for line in lines[1:]:
    p = line.split(None, 6)
    if len(p) < 7 or not p[4].isdigit():
      continue
    entries.append({"name": p[6], "dir": p[0].startswith("d"), "size": int(p[4]), "mtime": int(p[5])})
  entries.sort(key=lambda x: (not x["dir"], x["name"].lower()))
  return {"path": lines[0].strip(), "entries": entries}


def local_dir(path: str) -> Path:
  p = Path(path or CFG["download_dir"]).expanduser()
  if not p.is_absolute():
    p = REPO / p
  p.mkdir(parents=True, exist_ok=True)
  return p


def download(remote: str, dest_dir: str, rename: str = "") -> dict:
  target = MON.target
  kind = run_text(f"f={shq(remote)}; if [ -d \"$f\" ]; then echo dir; elif [ -f \"$f\" ]; then "
                  f"stat -c %s \"$f\"; else echo missing; fi").strip()
  if kind == "missing" or not kind:
    raise RuntimeError(f"Not found on the remote: {remote}")
  dest = local_dir(dest_dir)
  rp = PurePosixPath(remote)
  if kind == "dir":
    p = target.popen(f"tar -cf - -C {shq(str(rp.parent))} {shq(rp.name)}", merge_err=False)
    with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
      tf.extractall(dest, filter="data")
    p.wait()
    return {"local": str(dest / rp.name), "bytes": None, "dir": True}
  name = Path(rename).name if rename else rp.name
  out, tmp, n = dest / name, dest / (name + ".part"), 0
  p = target.popen(f"cat {shq(remote)}", merge_err=False)
  with open(tmp, "wb") as fh:
    while True:
      data = p.stdout.read(1 << 16)
      if not data:
        break
      fh.write(data)
      n += len(data)
  p.wait()
  if n != int(kind):
    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Download was cut short ({n} of {kind} bytes). Try again.")
  tmp.replace(out)
  return {"local": str(out), "bytes": n, "dir": False}


def sync_preview() -> dict:
  """Which local project files differ from the remote copy."""
  paths = [p for p in CFG["sync_paths"] if (REPO / p).exists()]
  if not paths:
    raise RuntimeError("None of the project paths to upload exist locally.")
  try:
    raw = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z", "--", *paths], cwd=REPO,
                         capture_output=True, timeout=30, creationflags=NOWIN, check=True).stdout
    files = [f for f in raw.decode("utf-8", "replace").split("\0") if f]
  except (OSError, subprocess.SubprocessError):
    files = []
    for p in paths:
      root = REPO / p
      files += [p] if root.is_file() else [f.relative_to(REPO).as_posix() for f in root.rglob("*") if f.is_file()]
  files = [f for f in files if (REPO / f).is_file() and not any(fnmatch.fnmatch(f, pat) for pat in CFG["sync_exclude"])]
  rdir = CFG["project_dir"]
  out = run_text(f"cd {shq(rdir)} 2>/dev/null || exit 0\nfind {' '.join(shq(p) for p in paths)} -type f -print0 "
                 "2>/dev/null | xargs -0 md5sum 2>/dev/null\n", timeout=90)
  remote = {}
  for line in out.splitlines():
    if len(line) > 34 and line[32:34] in ("  ", " *"):
      remote[line[34:]] = line[:32]
  items = []
  for f in sorted(files):
    data = (REPO / f).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    if f not in remote:
      status = "new"
    elif remote[f] == md5:
      status = "same"
    else:  # "eol": same text, only Windows/Unix line endings differ
      lf = data.replace(b"\r\n", b"\n")
      alt = {hashlib.md5(lf).hexdigest(), hashlib.md5(lf.replace(b"\n", b"\r\n")).hexdigest()}
      status = "eol" if remote[f] in alt else "changed"
    items.append({"path": f, "size": len(data), "status": status})
  return {"remote_dir": rdir, "items": items}


def sync_upload(only: list[str] | None = None) -> dict:
  """Upload new and changed files; line-ending-only differences go only when asked for by name."""
  prev = sync_preview()
  todo = [i["path"] for i in prev["items"]
          if (i["status"] in ("new", "changed") if only is None else i["status"] != "same" and i["path"] in only)]
  if not todo:
    return {"uploaded": [], "remote_dir": prev["remote_dir"]}
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode="w") as tf:
    for f in todo:
      info = tf.gettarinfo(str(REPO / f), arcname=f)
      info.uid = info.gid = 0
      info.uname = info.gname = "root"
      info.mode = 0o644
      with open(REPO / f, "rb") as fh:
        tf.addfile(info, fh)
  rdir = prev["remote_dir"]
  rc, _, err = MON.target.run(f"mkdir -p {shq(rdir)} && tar -xf - -C {shq(rdir)}", timeout=300,
                              stdin_data=buf.getvalue())
  if rc != 0:
    raise RuntimeError(err or "Upload failed.")
  return {"uploaded": todo, "remote_dir": rdir}


# ----------------------------------------------------------------------------- start / stop a run

SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
SAFE_PATH = re.compile(r"^[A-Za-z0-9_./~-]+$")


def train_start(session: str, log: str, command: str) -> None:
  if not SAFE_NAME.match(session):
    raise RuntimeError("Session name can only use letters, digits, dot, dash and underscore.")
  if not SAFE_PATH.match(log):
    raise RuntimeError("Log path can only use letters, digits and . _ - / characters.")
  if not command.strip():
    raise RuntimeError("Enter the command that starts training.")
  tag = "VT_EOF_" + secrets.token_hex(4)
  out = run_text(
    f"tmux has-session -t {shq(session)} 2>/dev/null && {{ echo @@VT_BUSY@@; exit 0; }}\n"
    f"mkdir -p \"$(dirname {shq(log)})\"\ncat > /tmp/vt_run_{session}.sh <<'{tag}'\n{command.strip()}\n{tag}\n"
    f"tmux new-session -d -s {shq(session)} \"bash /tmp/vt_run_{session}.sh 2>&1 | tee {log}\" && echo @@VT_OK@@\n",
    timeout=40)
  if "@@VT_BUSY@@" in out:
    raise RuntimeError(f"A tmux session named {session} is already running. Stop it or pick another name.")
  if "@@VT_OK@@" not in out:
    raise RuntimeError("tmux could not start the run: " + out.strip()[-300:])
  with LOCK:
    CFG["launch"] = {"session": session, "log": log, "command": command.strip()}
    CFG["log_path"], CFG["tmux_session"] = log, session
    forget_fired_iteration_alerts()
    save_config()
  MON.reset_training()


# ----------------------------------------------------------------------------- http

def add_rule(body: dict) -> dict:
  who = str(body.get("who") or "you")[:40]
  with LOCK:
    n = max([int(r["id"][1:]) for r in CFG["rules"]] + [0]) + 1
    if body.get("kind") == "metric":
      key, op = str(body.get("key", "")), body.get("op")
      if not key or op not in ("<", ">"):
        raise RuntimeError("Choose a metric and whether to alert below or above the value.")
      rule = {"id": f"r{n}", "kind": "metric", "key": key, "op": op, "value": float(body["value"]),
              "by": who, "fired": None}
    else:
      at = int(body["at"])
      if at <= 0:
        raise RuntimeError("Iteration must be a positive number.")
      if MON.last_it is not None and at <= MON.last_it:
        raise RuntimeError(f"Training is already at iteration {MON.last_it}, past {at}.")
      if any(r["kind"] == "iter" and r["at"] == at and not r.get("fired") for r in CFG["rules"]):
        raise RuntimeError(f"There is already an alert at iteration {at}.")
      rule = {"id": f"r{n}", "kind": "iter", "at": at, "by": who, "fired": None}
    CFG["rules"].append(rule)
    save_config()
  return rule


class Handler(BaseHTTPRequestHandler):
  server_version = "VastRemote/1"

  def log_message(self, *a):
    pass

  # -- helpers
  def send_json(self, obj, code: int = 200) -> None:
    data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(data)))
    self.send_header("Cache-Control", "no-store")
    self.end_headers()
    self.wfile.write(data)

  def body(self) -> dict:
    n = int(self.headers.get("Content-Length") or 0)
    return json.loads(self.rfile.read(n) or b"{}") if n else {}

  def authed(self, q: dict) -> bool:
    host = (self.headers.get("Host") or "").split(":")[0]
    if host not in ("127.0.0.1", "localhost"):
      return False
    tok = self.headers.get("X-VT-Token") or (q.get("token") or [""])[0]
    return secrets.compare_digest(tok, TOKEN)

  # -- routes
  def do_GET(self):
    u = urlparse(self.path)
    q = parse_qs(u.query)
    try:
      if u.path in ("/", "/index.html"):
        html = (STATIC / "index.html").read_text(encoding="utf-8").replace("__TOKEN__", TOKEN).replace("__PY__", PY)
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)
        return
      if not u.path.startswith("/api/"):
        return self.send_json({"error": "Not found"}, 404)
      if not self.authed(q):
        return self.send_json({"error": "Not allowed"}, 403)
      if u.path == "/api/events":
        return self.stream()
      if u.path == "/api/status":
        return self.send_json(MON.state())
      if u.path == "/api/snapshot":
        with LOCK:
          snap = {"state": MON.state(), "rows": [MON.rows[k] for k in sorted(MON.rows)],
                  "term": list(TERM.entries), "events": list(EVENTS)}
        return self.send_json(snap)
      if u.path == "/api/log":
        n = int((q.get("n") or ["60"])[0])
        with LOCK:
          return self.send_json({"lines": list(MON.tail)[-n:]})
      if u.path == "/api/term/entry":
        e = TERM.by_id.get(int((q.get("id") or ["0"])[0]))
        return self.send_json(e or {"error": "No such console entry"}, 200 if e else 404)
      if u.path == "/api/discover":
        return self.send_json({"logs": discover(), "tmux": MON.tmux})
      if u.path == "/api/files":
        return self.send_json(list_remote((q.get("path") or [CFG["project_dir"]])[0]))
      if u.path == "/api/sync/preview":
        return self.send_json(sync_preview())
      self.send_json({"error": "Not found"}, 404)
    except (BrokenPipeError, ConnectionError):
      pass
    except Exception as exc:
      self.fail(exc)

  def do_POST(self):
    u = urlparse(self.path)
    q = parse_qs(u.query)
    try:
      if not u.path.startswith("/api/") or not self.authed(q):
        return self.send_json({"error": "Not allowed"}, 403)
      if u.path == "/api/upload":
        return self.upload(q)
      b = self.body()
      if u.path == "/api/connect":
        MON.connect(str(b.get("ssh", "")))
      elif u.path == "/api/disconnect":
        MON.disconnect()
      elif u.path == "/api/config":
        watch_changed = False
        with LOCK:
          for k in ("project_dir", "log_path", "tmux_session", "download_dir"):
            if k in b and isinstance(b[k], str):
              watch_changed |= k == "log_path" and b[k].strip() != CFG[k]
              CFG[k] = b[k].strip()
          if isinstance(b.get("sync_paths"), list):
            CFG["sync_paths"] = [str(p).strip().strip("/\\") for p in b["sync_paths"] if str(p).strip()]
          if isinstance(b.get("auto_follow"), bool):
            CFG["auto_follow"] = b["auto_follow"]
          if watch_changed:
            forget_fired_iteration_alerts()
          save_config()
        if watch_changed:
          MON.reset_training()
        MON.wake.set()
      elif u.path == "/api/rules/add":
        rule = add_rule(b)
        publish_state()
        return self.send_json({"ok": True, "rule": rule})
      elif u.path in ("/api/rules/remove", "/api/rules/rearm"):
        with LOCK:
          if u.path.endswith("remove"):
            CFG["rules"] = [r for r in CFG["rules"] if r["id"] != b.get("id")]
          else:
            for r in CFG["rules"]:
              if r["id"] == b.get("id"):
                r["fired"] = None
          save_config()
      elif u.path == "/api/term/run":
        cmd = str(b.get("cmd", "")).strip()
        if not cmd:
          raise RuntimeError("Type a command first.")
        e = TERM.run(str(b.get("who") or "you")[:40], cmd)
        if b.get("wait"):
          TERM.done[e["id"]].wait(timeout=min(float(b.get("timeout") or 120), 3600))
        return self.send_json(TERM.by_id.get(e["id"], e))
      elif u.path == "/api/term/kill":
        TERM.kill(int(b.get("id", 0)))
      elif u.path == "/api/term/note":
        return self.send_json(TERM.note(str(b.get("who") or "you")[:40], str(b.get("text", ""))[:4000]))
      elif u.path == "/api/download":
        res = download(str(b["remote"]), str(b.get("local_dir") or ""), str(b.get("rename") or ""))
        if b.get("local_dir"):
          with LOCK:
            CFG["download_dir"] = str(b["local_dir"])
            save_config()
        emit("info", "Downloaded", f"{b['remote']} saved to {res['local']}", who=str(b.get("who") or "you"))
        return self.send_json(res)
      elif u.path == "/api/sync":
        res = sync_upload(b.get("only"))
        if res["uploaded"]:
          emit("info", f"Uploaded {len(res['uploaded'])} project file(s)",
               ", ".join(res["uploaded"][:6]) + (" ..." if len(res["uploaded"]) > 6 else ""),
               who=str(b.get("who") or "you"))
        return self.send_json(res)
      elif u.path == "/api/train/start":
        train_start(str(b.get("session", "")).strip(), str(b.get("log", "")).strip(), str(b.get("command", "")))
        emit("info", "Run started", f"tmux session {b.get('session')}, log {b.get('log')}",
             who=str(b.get("who") or "you"))
      elif u.path == "/api/train/stop":
        session = CFG["tmux_session"]
        if not session:
          raise RuntimeError("No tmux session is being watched, so there is nothing to stop.")
        run_text(f"tmux kill-session -t {shq(session)}", timeout=30)
        emit("warn", "Run stopped by hand", f"tmux session {session} was ended.", who=str(b.get("who") or "you"))
        MON.wake.set()
      else:
        return self.send_json({"error": "Not found"}, 404)
      publish_state()
      self.send_json({"ok": True})
    except (BrokenPipeError, ConnectionError):
      pass
    except Exception as exc:
      self.fail(exc)

  def fail(self, exc: Exception) -> None:
    msg = "ssh timed out." if isinstance(exc, subprocess.TimeoutExpired) else (str(exc) or type(exc).__name__)
    try:
      self.send_json({"error": msg}, 400)
    except OSError:
      pass

  def upload(self, q: dict) -> None:
    """Raw request body -> a file in the given remote folder."""
    rdir = (q.get("dir") or [""])[0]
    name = PurePosixPath((q.get("name") or [""])[0].replace("\\", "/")).name
    if not rdir or not name or MON.target is None:
      raise RuntimeError("Choose a remote folder and a file.")
    left = int(self.headers.get("Content-Length") or 0)
    p = MON.target.popen(f"mkdir -p {shq(rdir)} && cat > {shq(rdir.rstrip('/') + '/' + name)}", feed_stdin=True)
    try:
      while left > 0:
        data = self.rfile.read(min(left, 1 << 16))
        if not data:
          break
        p.stdin.write(data)
        left -= len(data)
      p.stdin.close()
      err = p.stdout.read().decode("utf-8", "replace").strip()
      rc = p.wait(timeout=120)
    finally:
      if p.poll() is None:
        p.kill()
    if rc != 0 or left:
      raise RuntimeError(err or "Upload failed.")
    emit("info", "Uploaded", f"{name} to {rdir}")
    self.send_json({"ok": True, "remote": rdir.rstrip("/") + "/" + name})

  def stream(self) -> None:
    q = HUB.subscribe()
    try:
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-store")
      self.send_header("X-Accel-Buffering", "no")
      self.end_headers()
      self.wfile.write(b": connected\n\n")
      self.wfile.flush()
      while True:
        try:
          kind, data = q.get(timeout=15)
          self.wfile.write(f"event: {kind}\ndata: {data}\n\n".encode("utf-8"))
        except queue.Empty:
          self.wfile.write(b": ping\n\n")
        self.wfile.flush()
    except (BrokenPipeError, ConnectionError, OSError):
      pass
    finally:
      HUB.unsubscribe(q)


class Server(ThreadingHTTPServer):
  daemon_threads = True
  # Linux needs this to restart straight away (old connections linger in TIME_WAIT);
  # on Windows the same flag would let a second copy grab the port, so it stays off there.
  allow_reuse_address = not WINDOWS


MON = Monitor()
TERM = Terminal()


def already_running() -> dict | None:
  try:
    info = json.loads((DATA / "server.json").read_text(encoding="utf-8"))
    req = urllib.request.Request(f"http://127.0.0.1:{info['port']}/api/status", headers={"X-VT-Token": info["token"]})
    urllib.request.urlopen(req, timeout=2).read()
    return info
  except Exception:
    return None


def open_browser(url: str) -> None:
  """Open the page, except in a Linux session with no desktop (ssh, tty), where
  webbrowser would start a text browser and take over the terminal."""
  if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    return
  try:
    webbrowser.open(url)
  except Exception:
    pass


def _stop(signum, frame) -> None:
  raise KeyboardInterrupt


def main() -> None:
  ap = argparse.ArgumentParser(description="Vast remote: local control panel for a Vast.ai training box.")
  ap.add_argument("--port", type=int, default=8765)
  ap.add_argument("--no-browser", action="store_true", help="do not open the browser")
  args = ap.parse_args()
  DATA.mkdir(mode=0o700, exist_ok=True)
  running = already_running()
  if running:
    url = f"http://127.0.0.1:{running['port']}/"
    print(f"Vast remote is already running at {url}")
    if not args.no_browser:
      open_browser(url)
    return
  try:
    httpd = Server(("127.0.0.1", args.port), Handler)
  except OSError as exc:
    sys.exit(f"Port {args.port} is busy ({exc}). Pick another with --port.")
  (DATA / "server.json").write_text(json.dumps({"port": args.port, "token": TOKEN, "pid": os.getpid()}),
                                    encoding="utf-8")
  # Closing the terminal (SIGHUP) or `kill` (SIGTERM) should clean up like Ctrl+C does.
  for name in ("SIGTERM", "SIGHUP"):
    if hasattr(signal, name):
      signal.signal(getattr(signal, name), _stop)
  MON.start()
  if CFG["ssh"]:
    try:
      MON.connect(CFG["ssh"])
    except ValueError as exc:
      emit("bad", "Saved ssh command is not usable", str(exc))
  url = f"http://127.0.0.1:{args.port}/"
  print(f"Vast remote is running at {url}   (Ctrl+C to stop)")
  if not args.no_browser:
    open_browser(url)
  try:
    httpd.serve_forever()
  except KeyboardInterrupt:
    pass
  finally:
    MON.stop_tunnels()
    MON.stop_follow()
    (DATA / "server.json").unlink(missing_ok=True)


if __name__ == "__main__":
  main()
