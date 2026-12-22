# GPU runtime states

The scheduler (`scheduler.py`) manages at most one active GPU session. `RuntimeState` says what that session is doing. `/health` and `/admin/status` report the state in lower case, for example `ready`.

```mermaid
stateDiagram-v2
    [*] --> STOPPED
    STOPPED --> COALESCING : request arrives
    COALESCING --> STARTING : collection time over
    STARTING --> READY : model loaded, tunnel open
    STARTING --> STOPPED : start failed
    READY --> PROMOTING : larger GPU needed
    PROMOTING --> STARTING : old GPU stopped
    PROMOTING --> READY : drain timed out
    READY --> STOPPING : idle timeout
    STOPPING --> STOPPED : session stopped
    STOPPED --> STARTING : prewarm
    READY --> STARTING : prewarm while idle
    note right of STOPPING : shutdown() leads here from every state
```

| State | What is happening | What a new request does |
|---|---|---|
| `STOPPED` | There is no GPU session. | Starts one |
| `COALESCING` | The scheduler collects requests that arrive together (2.5 seconds by default), so that it picks one GPU for all of them. It stops early if they already need the largest GPU. | Joins the group |
| `STARTING` | A VM is created, the model is loaded and the tunnel is opened. If a GPU is unavailable, the next one in the fallback list is tried. | Waits |
| `READY` | The GPU serves requests. | Is served, or triggers a promotion |
| `PROMOTING` | A larger GPU is needed. Running responses finish first (up to 120 seconds by default), then the old session is stopped. | Waits |
| `STOPPING` | The session is being stopped. | Waits and then starts a new one; fails during a shutdown |

## Details the diagram leaves out

- **Promotion** starts when too many requests run at once, when a prompt needs a larger context than the current GPU offers and a larger GPU has it, or when `/admin/prewarm` asks for a larger GPU while requests are running. If the drain times out, the old GPU stays and the waiting requests are considered again.
- **Prewarm while idle** means a prewarm for a larger GPU when no request is running. It goes straight to `STARTING`. The old session is stopped in that state, before the new one is created.
- **A failed start** makes the waiting requests fail. An unexpected error in any start or promotion ends the same way, in `STOPPED`.
- **`shutdown()`** runs for `/admin/shutdown` and when the service exits. Waiting requests fail, every session is stopped, and the state becomes `STOPPED`. If the time budget runs out first, the state still becomes `STOPPED` and the log names the sessions that may still be running.
- **`begin_drain()`** comes before `shutdown()` when the service exits. New requests are refused while running responses may finish. During this time the state is `READY` if a GPU is active, `STOPPING` if a session is still being created or stopped, and `STOPPED` otherwise.
- **Reopening a dropped tunnel** happens within `READY` and is not a transition.
