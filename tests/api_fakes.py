"""A fake Colab API inside a fake `colab` installation. Nothing here touches the network."""

import venv
from pathlib import Path

PROJECT = "fake-project-42"

AUTH = r'''
import enum, json as J, os, sys, time, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
D = Path({d!r})
BASE = "https://colaboratory.googleapis.com/v1beta/"
CMD = dict(create="new", list="sessions", delete="stop", get="refresh")

class AuthProvider(str, enum.Enum):
    OAUTH2 = "oauth2"
    ADC = "adc"

class Response:
    def __init__(self, status, body):
        self.status_code, self.ok = status, status < 400
        self.text = body if isinstance(body, str) else J.dumps(body)
        self.content = self.text.encode()
    def json(self):
        return J.loads(self.text)

class Credentials:
    token = "ya29.OAUTH-SECRET"
    def __init__(self, quota):
        self.quota_project_id = quota
    def with_quota_project(self, project):
        return Credentials(project)

def read(name):
    path = D / name
    return path.read_text() if path.exists() else None

def write_line(file, **entry):
    with open(D / file, "a") as f:
        f.write(J.dumps(entry) + "\n")

def runtime(name):
    serial = len(list((D / "tokens").iterdir())) + 1
    (D / "tokens" / str(serial)).touch()
    ends = datetime.now(timezone.utc) + timedelta(seconds=float(read("token_ttl") or 3600))
    spec = J.loads((D / "server" / name).read_text() or "{{}}")
    return dict(name="runtimes/" + name,
        runtimeSpec=dict(dict(variant="VARIANT_GPU", accelerator="L4", shape="SHAPE_STANDARD"), **spec),
        connectionInfo=dict(token="TOKEN-SECRET-%d" % serial,
            url="https://8080-gpu-l4-s-fake%d-a.us-west4.prod.r.colab.dev" % serial,
            expireTime=ends.strftime("%Y-%m-%dT%H:%M:%S.%f") + "789Z"))

class Session:
    def __init__(self, provider):
        self.credentials = Credentials(read("cred_quota"))
        self.provider = provider
    def request(self, method, url, data=None, headers=None, timeout=None, params=None, json=None, **kwargs):
        assert url.startswith(BASE), url
        assert timeout is not None, "a request without a timeout"
        headers = dict((k.lower(), v) for k, v in (headers or {{}}).items())
        if self.credentials.quota_project_id:       # google-auth overwrites the header
            headers["x-goog-user-project"] = self.credentials.quota_project_id
        if isinstance(data, (str, bytes)):
            json = J.loads(data)
        path = url[len(BASE):].split("?")[0]
        query = dict(p.split("=", 1) for p in url.partition("?")[2].split("&") if p)
        query.update(params or {{}})
        kind, _, name = path.partition("/")
        op = "poll" if kind == "operations" else dict(POST="create", DELETE="delete").get(method) \
            or ("get" if name else "list")
        if op == "create":
            name = query["runtimeId"]
        write_line("api.jsonl", op=op, name=name, query=query, body=json, headers=headers,
                   pid=os.getpid(), argv=sys.argv, provider=self.provider.value, time=time.time())
        argv = [CMD.get(op, op)] + (["-s", name] if name else [])
        if op != "poll":
            write_line("calls.jsonl", event="start", cmd=CMD[op], pid=os.getpid(), argv=argv)
        fault = J.loads(read("fault_" + op) or "null")
        if op != "create" and read("fail_" + CMD.get(op, "")):      # how the older tests ask for it
            fault = dict(http=503, body=read("fail_" + CMD[op]))
        if fault and not fault.get("after"):
            return self.fail(fault)
        while op != "create" and (D / ("hold_" + CMD.get(op, "new"))).exists():
            if op == "poll":
                return Response(200, dict(name=path))
            time.sleep(0.01)
        status, body = getattr(self, op)(name, query, json)
        if op == "delete" or (op == "poll" and body.get("done")):
            write_line("calls.jsonl", event="end", cmd=CMD.get(op, "new"), pid=os.getpid(), argv=argv)
        return self.fail(fault) if fault else Response(status, body)
    def fail(self, fault):
        if "raise" in fault:
            raise OSError(fault["raise"])           # requests.RequestException is an OSError
        return Response(fault["http"], fault.get("body", ""))
    def create(self, name, query, body):
        op = str(uuid.uuid4())
        error = J.loads(read("refuse") or "null")
        if read("fail_new"):
            error = dict(code=9, message=read("fail_new"))
        if (D / "server" / name).exists():
            error = dict(code=6, message="exists")
        elif not error:
            (D / "server" / name).write_text(J.dumps(body["runtimeSpec"]))
            (D / "known" / name).touch()
        (D / "ops" / op).write_text(J.dumps(dict(name=name, error=error)))
        return 200, dict(name="operations/" + op, metadata=dict(runtime="runtimes/" + name))
    def poll(self, op, query, body):
        saved = J.loads((D / "ops" / op).read_text())
        done = dict(name="operations/" + op, done=True)
        if saved["error"]:
            return 200, dict(done, error=saved["error"])
        return 200, dict(done, response=runtime(saved["name"]))
    def get(self, name, query, body):
        if not (D / "server" / name).exists():
            return 404, dict(error=dict(code=404, status="NOT_FOUND"))
        return 200, runtime(name)
    def list(self, name, query, body):
        names = sorted(p.name for p in (D / "server").iterdir())
        return 200, dict(runtimes=[runtime(n) for n in names]) if names else {{}}
    def delete(self, name, query, body):
        found = (D / "server" / name).exists()
        for place in ("server", "known"):
            (D / place / name).unlink(missing_ok=True)
        if not found and str(query.get("allowMissing")).lower() != "true":
            return 404, dict(error=dict(code=404, status="NOT_FOUND"))
        return 200, {{}}

def get_credentials(config_path=None, provider=AuthProvider.OAUTH2):
    if (D / "signed_out").exists():
        print("\nTo authorize colab-cli, visit this URL in any browser:\n", file=sys.stderr)
        input("Enter the authorization code: ")
    return Session(provider)
'''

STATE = r'''
import json, os
from datetime import datetime
from pathlib import Path

class SessionState:
    FIELDS = dict(token_expires_at=None, variant="DEFAULT", accelerator="NONE", machine_shape="STANDARD")
    def __init__(self, *, name, token, url, endpoint, **more):      # ignores unknown fields, like pydantic
        self.name, self.token, self.url, self.endpoint = name, token, url, endpoint
        for key, default in self.FIELDS.items():
            setattr(self, key, more.get(key, default))
        if isinstance(self.token_expires_at, str):
            self.token_expires_at = datetime.fromisoformat(self.token_expires_at)

class StateStore:
    def __init__(self, path=None):
        self.path = path or os.path.expanduser("~/.config/colab-cli/sessions.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
    def _load(self):
        return json.loads(Path(self.path).read_text()) if os.path.exists(self.path) else {{}}
    def _save(self, sessions):
        Path(self.path).write_text(json.dumps(sessions))
    def add(self, state):
        if (Path({d!r}) / "store_broken").exists():
            raise OSError("No space left on device")
        entry = dict(vars(state))
        if entry["token_expires_at"] is not None:
            entry["token_expires_at"] = entry["token_expires_at"].isoformat()
        self._save(dict(self._load(), **{{state.name: entry}}))
    def get(self, name):
        entry = self._load().get(name)
        return entry and SessionState(**entry)
    def remove(self, name):
        sessions = self._load()
        sessions.pop(name, None)
        self._save(sessions)
'''

COLAB = r'''#!{py}
import json, os, sys, time
from pathlib import Path
D = Path({d!r})
a = sys.argv[1:]
cmd = next(x for x in a if x in ("new", "stop", "usage", "upload", "ssh", "sessions", "whoami"))
legacy = cmd in ("new", "sessions") or (cmd == "stop" and "--all" not in a)
with open(D / "calls.jsonl", "a") as f:
    f.write(json.dumps(dict(event="start", cmd="legacy_" + cmd if legacy else cmd, pid=os.getpid(), argv=a)) + "\n")
while (D / ("hold_" + cmd)).exists():
    time.sleep(0.01)
if legacy:
    sys.exit("the old API must not be used")
if (D / ("fail_" + cmd)).exists():
    sys.exit((D / ("fail_" + cmd)).read_text())
if cmd == "whoami":
    print("Email: someone@example.com")
if cmd == "usage":
    print("Balance: 100.0")
if cmd == "ssh":
    print("BOOTSTRAP_OK:" + json.dumps(dict(gpu_name="Fake L4", vram_mib=23034, parallel_slots=3, total_ctx=99000)))
'''

SSH = r'''#!{py}
import json, os, shlex, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
D = Path({d!r})
proxy = shlex.split(next(x for x in sys.argv if x.startswith("ProxyCommand=")).partition("=")[2])
name = proxy[proxy.index("-s") + 1]
path = proxy[proxy.index("--config") + 1] if "--config" in proxy else os.path.expanduser("~/.config/colab-cli/sessions.json")
entry = (json.loads(Path(path).read_text()) if os.path.exists(path) else {{}}).get(name)
with open(D / "tunnels.jsonl", "a") as f:
    f.write(json.dumps(dict(name=name, entry=entry)) + "\n")
if entry is None:
    sys.exit("a CPU runtime would be created now")
if datetime.fromisoformat(entry["token_expires_at"]) - datetime.now(timezone.utc) <= timedelta(minutes=5):
    sys.exit("[colab] session not found")          # the old API does not know it
os.execv({ssh!r}, [{ssh!r}, *sys.argv[1:]])
'''


def render_api(workdir: Path) -> Path:
    """Fake Google Colab API behind a fake `colab` installation. Returns the `colab` script."""
    for name in ("server", "known", "ops", "tokens"):
        (workdir / name).mkdir(parents=True, exist_ok=True)
    venv.create(workdir / "venv", symlinks=True, with_pip=False)
    python = workdir / "venv" / "bin" / "python"
    (package,) = (workdir / "venv" / "lib").glob("python3*/site-packages")
    (package / "colab_cli").mkdir()
    (package / "colab_cli" / "__init__.py").touch()
    for name, text in (("auth", AUTH), ("state", STATE)):
        (package / "colab_cli" / f"{name}.py").write_text(text.format(d=str(workdir)))
    colab = workdir / "colab"
    colab.write_text(COLAB.format(py=python, d=str(workdir)))
    colab.chmod(0o755)
    return colab


def render_checked_ssh(workdir: Path, bindir: Path, plain_ssh: Path) -> Path:
    """An `ssh` that first looks at the session record, as `colab ssh --proxy-mode` does."""
    bindir.mkdir(parents=True, exist_ok=True)
    script = bindir / "ssh"
    python = workdir / "venv" / "bin" / "python"
    script.write_text(SSH.format(py=python, d=str(workdir), ssh=str(plain_ssh)))
    script.chmod(0o755)
    return script
