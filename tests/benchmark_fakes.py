"""Fakes for test_benchmark.py: systemd, and a Colab whose model answers as a test tells it to.

They extend the fake `colab` and `ssh` of shutdown_fakes.py. colab-serve itself is the real one.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

from tests.shutdown_fakes import FakeCommands

# --- Colab ------------------------------------------------------------------------------------

# Lists of faults and refusals of which every call takes the next one.
TAKE = '''
def take(name):
    left = J.loads(read(name) or "[]")
    first = left.pop(0) if left else None
    (D / name).write_text(J.dumps(left))
    return first

class Session:'''

AUTH_CHANGES = {
    "\nclass Session:": TAKE,
    'J.loads(read("fault_" + op) or "null")': 'take("faults_" + op) or J.loads(read("fault_" + op) or "null")',
    # A deletion that is accepted, but does not happen yet.
    '(D / "server" / name).unlink(missing_ok=True)': '(D / "linger").exists() or (D / "server" / name).unlink(missing_ok=True)',
    'J.loads(read("refuse") or "null")': 'take("refusals") or J.loads(read("refuse") or "null")',
}

COLAB_CHANGES = {
    'print("Balance: 100.0")': 'print("Current balance: " + (D / "balance").read_text() + " compute units")',
    "dict(gpu_name=\"Fake L4\", vram_mib=23034, parallel_slots=3, total_ctx=99000)": "report()",
    "a = sys.argv[1:]\n": '''a = sys.argv[1:]
def report():
    env = dict(x.split("=", 1) for x in a[a.index("env"):] if "=" in x)
    version = env.get("LLAMA_CPP_VERSION") or (D / "newest").read_text()
    return dict(dict(gpu_name="Fake L4", vram_mib=23034, quant=env["QUANT"], llama_cpp_version=version,
        parallel_slots=int(env["PARALLEL_SLOTS"]), total_ctx=int(env["TOTAL_CTX"])),
        **json.loads((D / "gpu.json").read_text()))
''',
}

# The tunnel, with llama-server at its other end. The text of the last message names the task;
# `replies.json` has a list of replies for a task, one for each time that it is asked.
SSH = r'''#!{py}
import json, os, struct, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
D = Path({d!r})
port = int(sys.argv[sys.argv.index("-L") + 1].split(":")[1])
lock, active, finished, most = threading.Lock(), [], [], 0

def wait(condition):
    ends = time.monotonic() + 30
    while not condition() and time.monotonic() < ends:
        time.sleep(0.01)

def single(value):          # llama-server stores these numbers with single precision
    return struct.unpack("f", struct.pack("f", value))[0]

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass
    def send(self, status, data):
        data = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path != "/slots":
            return self.send(200, dict(status="ok"))
        show = (D / "slots_show").read_text()       # everything, only finished work, or no parameters
        with lock:
            bodies = [(body, True) for body in active if show != "finished"] + [(body, False) for body in finished[-1:]]
        params = dict(temperature=0.8, top_k=40, top_p=0.95, min_p=0.05, presence_penalty=0.0,
            frequency_penalty=0.0, repeat_penalty=1.0, dry_multiplier=0.0, samplers=["top_k"])
        slots = json.loads((D / "other_slots.json").read_text())
        for body, busy in bodies:
            used = dict((k, single(body.get(k, v)) if type(v) is float else body.get(k, v)) for k, v in params.items())
            used = dict(dict(used, seed=body["seed"]), **json.loads((D / "slots.json").read_text()))
            slots.append(dict(is_processing=busy, params=used))
        if show == "no parameters":
            slots = [dict(is_processing=slot["is_processing"]) for slot in slots]
        self.send(200, slots + [dict(is_processing=False)])
    def do_POST(self):
        global most
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        task = body["messages"][-1]["content"]
        with lock:
            active.append(body)
            most = max(most, len(active))
            log = D / "requests.jsonl"
            earlier = [json.loads(x)["task"] for x in log.read_text().splitlines()] if log.exists() else []
            with open(log, "a") as f:
                f.write(json.dumps(dict(task=task, body=body, active=len(active))) + "\n")
        try:
            replies = json.loads((D / "replies.json").read_text()).get(task, [])
            self.answer(task, body, dict(enumerate(replies)).get(earlier.count(task), dict()))
        except OSError:
            self.close_connection = True
        finally:
            with lock:
                if body in active:
                    active.remove(body)
    def event(self, data):
        data = b"data: " + (data if type(data) is bytes else json.dumps(data, ensure_ascii=False).encode()) + b"\n\n"
        self.wfile.write(b"%x\r\n%b\r\n" % (len(data), data))
        self.wfile.flush()
    def answer(self, task, body, reply):
        end = reply.get("end", "done")
        if end == "400":
            return self.send(400, dict(error=dict(code=400, message="no such template", type="invalid_request_error")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.event(dict(choices=[dict(delta=dict(role="assistant", content=None))]))
        self.event(dict(choices=[dict(delta=dict(reasoning_content="Hm. "))]))
        text = reply.get("text", "Answer to " + task)
        if text:
            self.event(dict(choices=[dict(delta=dict(content=text))]))
        wait(lambda: most >= int((D / "together").read_text()))
        if reply.get("hold"):
            wait((D / "release").exists)
        if end == "drop":
            self.close_connection = True
            return
        if end == "error":
            self.event(dict(error=dict(code=502, message="lost", type="server_error")))
        else:
            self.event(dict(choices=[dict(delta=dict(), finish_reason=reply.get("finish", "stop"))]))
            if end != "no usage":
                self.event(dict(choices=[], usage=dict(prompt_tokens=7, completion_tokens=reply.get("tokens", 11))))
            if end != "not done":
                with lock:
                    active.remove(body)
                    finished.append(body)
                self.event(b"[DONE]")
        self.wfile.write(b"0\r\n\r\n")

server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
with open(D / "calls.jsonl", "a") as f:
    f.write(json.dumps(dict(event="start", cmd="tunnel", pid=os.getpid())) + "\n")
server.serve_forever()
'''

# --- systemd ----------------------------------------------------------------------------------

SYSTEMD_RUN = r'''#!{py}
import json, os, subprocess, sys
from pathlib import Path
D = Path({d!r})
argv = sys.argv[1:]
options, cmd = argv[:argv.index("--")], argv[argv.index("--") + 1:]
if (D / "no_systemd").exists():
    sys.exit("Failed to connect to bus")
if "--wait" in options:
    sys.exit(subprocess.run(cmd).returncode)
values = [o.partition("=")[2] for o in options if o.startswith("--setenv=")]
env = dict((name, os.environ[name]) for name in values)
given = dict(o.removeprefix("--property=").split("=", 1) for o in options if "=" in o)
kind = "timer" if any(o.startswith("--on-") for o in options) else "service"
with open(D / "units.jsonl", "a") as f:
    f.write(json.dumps(dict(kind=kind, unit=given["--unit"], argv=argv, cmd=cmd, env=env, given=given)) + "\n")
if (D / ("fail_" + kind)).exists():
    sys.exit("no " + kind)
file = D / "units" / (given["--unit"] + "." + kind)
if kind == "timer":
    file.touch()
else:
    log = open(given["StandardOutput"].removeprefix("append:"), "a")
    process = subprocess.Popen(cmd, env=env, cwd=given["WorkingDirectory"], stdin=subprocess.DEVNULL,
        stdout=log, stderr=log, start_new_session=True)
    file.write_text(str(process.pid))
'''

SYSTEMCTL = r'''#!{py}
import os, signal, sys, time
from pathlib import Path
D = Path({d!r})
if sys.argv[2] == "show-environment":
    print((D / "manager_env").read_text())
    sys.exit()
assert sys.argv[1:3] == ["--user", "stop"], sys.argv
file = D / "units" / sys.argv[3]
if not file.exists():
    sys.exit(5)
if file.suffix == ".service":
    pid, ends, signum = int(file.read_text()), time.monotonic() + 45, signal.SIGTERM
    try:
        os.killpg(pid, signum)
        while True:
            os.killpg(pid, 0 if time.monotonic() < ends else signal.SIGKILL)
            time.sleep(0.02)
    except ProcessLookupError:
        pass
file.unlink()
'''

SYSTEMD_INHIBIT = r'''#!{py}
import os, sys
cmd = [a for i, a in enumerate(sys.argv[1:], 1) if not all(x.startswith("--") for x in sys.argv[1:i + 1])]
os.execvp(cmd[0], cmd)
'''


def change(path: Path, changes: dict[str, str]) -> None:
    text = path.read_text()
    for old, new in changes.items():
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    path.write_text(text)


class BenchCommands(FakeCommands):
    """`colab`, `ssh` and systemd. What the tests change are files in `root`."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        (auth,) = root.glob("venv/lib/python3*/site-packages/colab_cli/auth.py")
        change(auth, AUTH_CHANGES)
        change(self.colab, COLAB_CHANGES)
        (root / "units").mkdir()
        for name, text in (
            ("ssh", SSH),
            ("systemd-run", SYSTEMD_RUN),
            ("systemctl", SYSTEMCTL),
            ("systemd-inhibit", SYSTEMD_INHIBIT),
        ):
            script = root / "bin" / name
            script.write_text(text.replace("{py}", sys.executable).replace("{d!r}", repr(str(root))))
            script.chmod(0o755)
        self.set(balance="100.0", newest="b100", manager_env="", together="0", slots_show="all")
        self.set(gpu={}, slots={}, other_slots=[], replies={})

    def set(self, **files: Any) -> None:
        """Write files at once: text as it is, and anything else as JSON."""
        for name, value in files.items():
            json_file = name in ("gpu", "slots", "other_slots", "replies")
            path = self.root / (f"{name}.json" if json_file else name)
            draft = path.with_suffix(".draft")
            draft.write_text(value if isinstance(value, str) else json.dumps(value))
            draft.replace(path)

    def _lines(self, name: str) -> list[dict[str, Any]]:
        path = self.root / name
        # The last line may still be being written.
        lines = path.read_text().split("\n")[:-1] if path.exists() else []
        return [json.loads(line) for line in lines]

    @property
    def requests(self) -> list[dict[str, Any]]:
        return self._lines("requests.jsonl")

    @property
    def asked(self) -> list[str]:
        return [request["task"] for request in self.requests]

    @property
    def creates(self) -> list[dict[str, Any]]:
        return [call for call in self._lines("api.jsonl") if call["op"] == "create"]

    @property
    def deleted(self) -> set[str]:
        """Names of all VMs that somebody asked Colab to delete."""
        return {call["name"] for call in self._lines("api.jsonl") if call["op"] == "delete"}

    def remove(self, *names: str) -> None:
        for name in names:
            (self.root / name).unlink()

    def units(self, kind: str) -> list[dict[str, Any]]:
        """All units that were started, also those that have ended."""
        return [unit for unit in self._lines("units.jsonl") if unit["kind"] == kind]

    @property
    def timers(self) -> list[str]:
        return sorted(path.stem for path in (self.root / "units").glob("*.timer"))

    @property
    def services(self) -> list[int]:
        """Process groups of the services that systemd has not stopped."""
        return [int(path.read_text()) for path in (self.root / "units").glob("*.service")]

    def kill_services(self) -> None:
        for pid in self.services:
            try:
                os.killpg(pid, signal.SIGKILL)
                while True:
                    os.killpg(pid, 0)
                    time.sleep(0.01)
            except ProcessLookupError:
                pass
