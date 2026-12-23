"""Calls the official Colab API with the sign-in of the installed `colab` command.

colab_driver.py runs this file as a separate process with the Python of that command, not with
ours: write it for Python 3.12 and import nothing but the standard library and `colab_cli`. It
can go once the `colab` command supports the official API itself.

The Google Cloud project comes from the environment. The only output is one JSON object: the
result, or `error` with a reason. Free text from the API stays in here, because it can contain
the project, tokens and addresses.
"""

import argparse
import contextlib
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone

_API = "https://colaboratory.googleapis.com/v1beta/"

# Names of the google.rpc status codes, by number.
_CODES = (
    "OK",
    "CANCELLED",
    "UNKNOWN",
    "INVALID_ARGUMENT",
    "DEADLINE_EXCEEDED",
    "NOT_FOUND",
    "ALREADY_EXISTS",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "FAILED_PRECONDITION",
    "ABORTED",
    "OUT_OF_RANGE",
    "UNIMPLEMENTED",
    "INTERNAL",
    "UNAVAILABLE",
    "DATA_LOSS",
    "UNAUTHENTICATED",
)
_UNCLEAR_CODES = (1, 2, 4, 13, 14, 15)  # the VM may exist all the same

# `colab` renews a token with less than 5 minutes left through its old API. That API may not know
# the VM, and `colab` would then delete the session.
_MIN_TOKEN_LIFE = timedelta(minutes=10)


class _Failure(Exception):
    """Ends the script. `error` is one of:

    incompatible: `colab_cli` is not what this script expects
    auth: nobody is signed in
    failed: nothing was sent
    refused: the API said no; `status` and perhaps `reason` say why
    unclear: whether the request took effect is unknown
    """

    def __init__(self, error, **details):
        super().__init__(error)
        self.report = {"error": error, **details}


def _load_cli():
    """Import what this script needs from `colab_cli`, and check that it works as expected."""
    try:
        from colab_cli import auth, state

        for provider in ("oauth2", "adc"):
            auth.AuthProvider(provider)
        fields = {
            "name": "n",
            "token": "t",
            "url": "u",
            "endpoint": "e",
            "token_expires_at": datetime.now(timezone.utc),
            "variant": "GPU",
            "accelerator": "L4",
            "machine_shape": "STANDARD",
        }
        example = state.SessionState(**fields)  # drops fields that it does not know
        compatible = all(getattr(example, key) == value for key, value in fields.items()) and all(
            callable(function)
            for function in (
                auth.get_credentials,
                state.StateStore.add,
                state.StateStore.get,
                state.StateStore.remove,
            )
        )
    except Exception:
        compatible = False
    if not compatible:
        raise _Failure("incompatible")
    return auth, state


def _sign_in(auth, provider):
    try:
        session = auth.get_credentials(provider=auth.AuthProvider(provider))
    except (EOFError, SystemExit):  # it asked for a code, or gave up
        raise _Failure("auth") from None
    except Exception as exc:
        raise _Failure("failed", detail=type(exc).__name__) from None
    try:
        # A header would not do: the project of the credentials themselves would replace it.
        session.credentials = session.credentials.with_quota_project(
            os.environ["COLAB_SERVE_GOOGLE_CLOUD_PROJECT"]
        )
    except AttributeError:
        raise _Failure("incompatible") from None
    except Exception as exc:
        raise _Failure("failed", detail=type(exc).__name__) from None
    return session


def _reason(error):
    details = error.get("details") if isinstance(error, dict) else None
    for detail in details if isinstance(details, list) else []:
        reason = detail.get("reason") if isinstance(detail, dict) else None
        if isinstance(reason, str) and re.fullmatch(r"[A-Z0-9_]{1,63}", reason):
            return reason
    return None


def _json_object(response):
    try:
        body = response.json()
    except Exception:
        return None
    return body if isinstance(body, dict) else None


def _request(session, method, path, *, timeout=60, **options):
    """Send one request and return its response, or raise if the API did not accept it."""
    try:
        response = session.request(method, _API + path, timeout=timeout, **options)
    except Exception as exc:  # those of google.auth and requests have no common base
        raise _Failure("unclear", detail=type(exc).__name__) from None
    status = f"HTTP {response.status_code}"
    if 400 <= response.status_code < 500:
        body = _json_object(response) or {}
        raise _Failure("refused", status=status, reason=_reason(body.get("error")))
    if not 200 <= response.status_code < 300:
        raise _Failure("unclear", detail=status)
    return response


def _call(session, method, path, **options):
    """Like `_request`, but return the JSON object in the response."""
    body = _json_object(_request(session, method, path, **options))
    if body is None:
        raise _Failure("unclear", detail="unreadable response")
    return body


def _poll(session, operation):
    """Return the state of an operation, or nothing if there is no usable answer this time."""
    try:
        return _call(session, "GET", operation, timeout=10)
    except _Failure as exc:
        status = exc.report.get("status")
        if status in (None, "HTTP 429"):  # a network error, HTTP 5xx or a rate limit
            return {}
        raise _Failure("unclear", detail=status) from None


def _save(state, store, name, runtime, config):
    """Write the connection of a VM to the session file of `colab`."""
    try:
        connection = runtime["connectionInfo"]
        spec = runtime.get("runtimeSpec") or {}
        expires = max(
            datetime.fromisoformat(connection["expireTime"]),
            datetime.now(timezone.utc) + _MIN_TOKEN_LIFE,
        )
        session = state.SessionState(
            name=name,
            token=connection["token"],
            url=connection["url"],
            endpoint=name,
            token_expires_at=expires,
            variant="GPU",
            accelerator=spec.get("accelerator") or "NONE",
            machine_shape="HIGH_RAM" if spec.get("shape") == "SHAPE_HIGHMEM" else "STANDARD",
        )
        complete = bool(session.token and session.url)
    except Exception:
        complete = False
    if not complete:
        raise _Failure("unclear", detail="no usable connection information")
    try:
        path = config or os.path.expanduser("~/.config/colab-cli/sessions.json")
        if os.path.exists(path):
            os.chmod(path, 0o600)  # the umask makes a new file private
        store.add(session)
    except Exception as exc:
        detail = f"could not write the session file of `colab`: {type(exc).__name__}"
        raise _Failure("unclear", detail=detail) from None


def _create(session, state, config, name, gpu, shape):
    try:
        store = state.StateStore(config)
    except Exception as exc:
        raise _Failure("failed", detail=type(exc).__name__) from None
    # Sent once, whatever happens: a repeated request could start a second VM.
    operation = _call(
        session,
        "POST",
        "runtimes",
        params={"runtimeId": name, "requestId": str(uuid.uuid4())},
        json={"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": gpu, "shape": shape}},
    )
    path = operation.get("name")
    if not isinstance(path, str) or not path.startswith("operations/"):
        raise _Failure("unclear", detail="unreadable response")
    while not (operation := _poll(session, path)).get("done"):
        time.sleep(1)
    if error := operation.get("error"):
        code = error.get("code") if isinstance(error, dict) else None
        if not isinstance(code, int):
            raise _Failure("unclear", detail="unreadable response")
        status = _CODES[code] if 0 <= code < len(_CODES) else f"code {code}"
        if code in _UNCLEAR_CODES:
            raise _Failure("unclear", detail=status)
        raise _Failure("refused", status=status, reason=_reason(error))
    _save(state, store, name, operation.get("response"), config)
    return {}


def _refresh(session, state, config, name):
    """Get the current connection of a VM; the API renews a token that is about to expire."""
    runtime = _call(session, "GET", f"runtimes/{name}")
    try:
        store = state.StateStore(config)
    except Exception as exc:
        raise _Failure("failed", detail=type(exc).__name__) from None
    _save(state, store, name, runtime, config)
    return {}


def _delete(session, state, config, name):
    try:
        _request(session, "DELETE", f"runtimes/{name}", params={"allowMissing": "true"})
    except _Failure as exc:
        if exc.report.get("status") != "HTTP 404":
            raise
    with contextlib.suppress(Exception):  # the VM is gone; a leftover entry does no harm
        state.StateStore(config).remove(name)
    return {}


def _list(session, state, config):
    runtimes = _call(session, "GET", "runtimes").get("runtimes", [])
    try:
        found = []
        for runtime in runtimes:
            kind, name = runtime["name"].split("/")
            if kind != "runtimes" or not name:
                raise ValueError
            variant = (runtime.get("runtimeSpec") or {}).get("variant")
            found.append({"name": name, "cpu": variant == "VARIANT_CPU"})
    except (AttributeError, KeyError, TypeError, ValueError):
        raise _Failure("unclear", detail="unreadable response") from None
    return {"runtimes": found}


_OPERATIONS = {"create": _create, "refresh": _refresh, "delete": _delete, "list": _list}


def _run(arguments):
    auth, state = _load_cli()
    if arguments.operation == "check":
        return {}
    session = _sign_in(auth, arguments.auth)
    operation = _OPERATIONS[arguments.operation]
    return operation(session, state, arguments.config, *arguments.arguments)


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth", required=True)
    parser.add_argument("--config")
    parser.add_argument("operation", choices=["check", *_OPERATIONS])
    parser.add_argument("arguments", nargs="*")
    arguments = parser.parse_args()
    os.umask(0o077)
    with contextlib.redirect_stdout(sys.stderr):  # `colab_cli` may print something
        try:
            result = _run(arguments)
        except _Failure as exc:
            result = exc.report
    print(json.dumps(result))


if __name__ == "__main__":
    _main()
