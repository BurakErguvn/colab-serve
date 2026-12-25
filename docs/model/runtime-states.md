# GPU runtime states

The scheduler (`scheduler.py`) manages at most one active GPU session. `RuntimeState` says what that session is doing. `/health` and `/admin/status` report the state in lower case, for example `ready`.

```mermaid
stateDiagram-v2
    [*] --> STOPPED
    STOPPED --> COALESCING : request arrives
    COALESCING --> STARTING : collection time over
    COALESCING --> STOPPED : all requests left
    STOPPED --> STARTING : orphaned session found
    STARTING --> READY : model ready, tunnel open
    STARTING --> STOPPED : start failed or not needed any more
    READY --> STOPPING : idle timeout
    READY --> STOPPING : dropped tunnel cannot be reopened
    STOPPING --> STOPPED : session stopped
    STOPPED --> STARTING : prewarm
    note right of STOPPING : shutdown() leads here from every state
```

| State | What is happening | What a new request does |
|---|---|---|
| `STOPPED` | There is no GPU session. | Starts one |
| `COALESCING` | The scheduler collects requests that arrive together (2.5 seconds by default), so that it picks a GPU whose context is large enough for the longest prompt among them. Their number does not matter. It stops early if they already need the largest GPU. | Joins the group |
| `STARTING` | An orphaned session is adopted, or a VM is created, the model is loaded and the tunnel is opened. If a GPU is unavailable, the next one in the fallback list is tried. | Waits |
| `READY` | The GPU serves requests. | Is passed on to it; if all slots are busy, it waits there for a free one |
| `STOPPING` | The session is being stopped. | Waits and then starts a new one; fails during a shutdown |

## Details the diagram leaves out

- **A running GPU is never replaced by another one.** Colab refuses a second GPU while one is running, so the old one would have to stop before anybody knows whether the new one is available. It stops when it is idle, when its tunnel is lost for good, or when the user or the service exit stops it.
- **More requests than slots** are all passed on to `llama-server`, which serves them in their order of arrival. They count as in flight, not as queued, so the GPU is not idle while they wait.
- **Prewarm** starts a GPU only if there is none. While a GPU runs, it resets the idle time and returns the status, whatever size it asks for.
- **Orphaned sessions** are sessions that an earlier colab-serve process on this computer started and no longer manages, for example after a crash. The scheduler looks for them when the service starts, every five minutes while there is no GPU session, and before it creates a new one. It adopts the newest one that matches the current settings: only the tunnel has to be opened. All others are stopped, and the state stays `STOPPED` while that happens in the background. If adopting fails, the session is stopped, the state returns to `STOPPED`, and waiting requests start a new GPU instead of failing. A session that the scheduler has already tried to stop is never adopted.
- **Requests that leave**, because their client closed the connection, stop counting at once. If nobody waits any more, no new GPU is requested. A VM that has already been requested still becomes `READY`, so that a retry finds it, and the idle timeout stops it otherwise. A start that `/admin/prewarm` began goes on without any waiting request.
- **Connecting to a new GPU** happens within `STARTING`. If the tunnel cannot be opened, the scheduler tries again for about 60 seconds, with 5 seconds between attempts, even if nobody waits any more. If all attempts fail, the session is stopped and the start has failed.
- **How far a start has come** is reported as `startup_phase` while the state is `STARTING`: the phase, how long it has been running, the GPU, and the GPUs that were unavailable. Phases are not states: nothing waits for them.
- **A failed start** makes the waiting requests fail. An unexpected error during a start ends the same way, in `STOPPED`.
- **`shutdown()`** runs for `/admin/shutdown` and when the service exits. Waiting requests fail, every session is stopped, and the state becomes `STOPPED`. If the time budget runs out first, the state still becomes `STOPPED` and the log names the sessions that may still be running.
- **`begin_drain()`** comes before `shutdown()` when the service exits. New requests are refused while running responses may finish. During this time the state is `READY` if a GPU is active, `STOPPING` if a session is still being created or stopped, and `STOPPED` otherwise.
- **Reopening a dropped tunnel** happens within `READY` and is not a transition. The next request notices the drop and tries for about 60 seconds, with 5 seconds between attempts; other requests wait for the result. If all attempts fail, the session is stopped, and waiting requests start a new GPU instead of failing. That GPU is not requested before the stop has finished, even if the request that noticed the drop has left.
- **`READY` always has an active session,** and no other state has one.
