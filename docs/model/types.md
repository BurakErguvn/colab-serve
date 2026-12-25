# Types by module

One diagram for each module that defines public classes. The boxes show selected members, not all of them. A box without members belongs to another module, or needs none to be understood. Names that start with an underscore are internal to their module.

An arrow starts at the type whose code has the link. Solid arrows mean "holds", dashed arrows mean "uses" or "creates", and hollow arrowheads point to the general type.

## `catalog.py`

```mermaid
classDiagram
    class GPUHardwareSpec {
        +colab_gpu
        +usable_vram_gb
        +bandwidth_gbps
        +est_cu_per_hour
    }
    class ModelProfile {
        +hf_repo
        +default_quant
        +vram_weights_gb
        +max_native_ctx
    }
```

`GPUHardwareSpec` describes a GPU that Colab offers, `ModelProfile` a model. Both are plain facts and do not know about each other.

## `config.py`

```mermaid
classDiagram
    class Settings {
        +preset
        +model_profile
        +gpu_tiers
        +idle_timeout_seconds
    }
    class GPUTierConfig {
        +parallel_slots
        +total_ctx
        +max_ctx_per_slot
        +fallback_tiers
    }
    Settings --> ModelProfile : model_profile
    Settings --> GPUTierConfig : gpu_tiers
```

A `GPUTierConfig` says how one GPU runs the chosen model: how many requests at once, and how much context for each. `llama-server` divides the total context equally, so `max_ctx_per_slot` is always `total_ctx` divided by `parallel_slots`. The functions in `tier_selector.py` compute it from a `ModelProfile` and a `GPUHardwareSpec`; the tier itself keeps no link to them. GPUs that cannot run the model get no tier.

## `colab_driver.py`

```mermaid
classDiagram
    class RuntimeBackend {
        <<Protocol>>
        +create_session()
        +bootstrap_server()
        +open_tunnel()
        +stop_session()
        +list_sessions()
        +on_phase
    }
    class ColabCLIBackend
    class AuthInfo {
        +authenticated
    }
    class UsageSnapshot {
        +balance_cu
    }
    class BootstrapResult {
        +gpu_name
        +parallel_slots
        +total_ctx
    }
    class TunnelHandle {
        +base_url
        +is_alive
        +close()
    }
    class OrphanedSession {
        +session_name
        +tier
        +bootstrap
        +started_at
    }
    class ColabDriverError
    class AuthRequiredError
    class QuotaUnavailableError
    RuntimeBackend <|.. ColabCLIBackend
    RuntimeBackend ..> AuthInfo : check_auth()
    RuntimeBackend ..> UsageSnapshot : get_usage()
    RuntimeBackend ..> BootstrapResult : bootstrap_server()
    RuntimeBackend ..> TunnelHandle : open_tunnel()
    RuntimeBackend ..> OrphanedSession : list_sessions()
    OrphanedSession --> BootstrapResult : bootstrap
    OrphanedSession --> GPUTierConfig : tier
    ColabCLIBackend ..> ColabDriverError : raises
    ColabDriverError <|-- AuthRequiredError
    ColabDriverError <|-- QuotaUnavailableError
```

`RuntimeBackend` is everything the scheduler needs from Colab. `ColabCLIBackend` does it with real commands; tests use a fake that costs nothing. `QuotaUnavailableError` means that a GPU could not be allocated, so the scheduler tries the next one. `on_phase` is set by the scheduler; the driver calls it when the VM script reports a new phase.

`OrphanedSession` is a session that colab-serve started from this computer and that no running colab-serve process manages any more, for example after a crash. `tier` and `bootstrap` are empty if the session does not match the current settings or its start never finished; such a session is only stopped.

## `scheduler.py`

```mermaid
classDiagram
    class ColabRuntimeManager {
        +acquire()
        +prewarm()
        +begin_drain()
        +shutdown()
        +get_status()
    }
    class RuntimeState {
        <<enumeration>>
    }
    class ActiveLease {
        +base_url
        +release()
    }
    class ActiveSession {
        +tier
        +bootstrap
        +tunnel
    }
    class SessionHistoryEntry {
        +stop_reason
        +cu_delta
    }
    class _Waiter {
        +estimated_ctx
    }
    class _OwnedSession {
        +create_task
        +stop_task
    }
    ColabRuntimeManager --> RuntimeState : state
    ColabRuntimeManager --> RuntimeBackend : controls Colab through
    ColabRuntimeManager --> ActiveSession : active session
    ColabRuntimeManager ..> ActiveLease : acquire()
    ColabRuntimeManager ..> OrphanedSession : adopts or stops
    ColabRuntimeManager --> _Waiter : waiting requests
    ColabRuntimeManager --> _OwnedSession : sessions to clean up
    ColabRuntimeManager --> SessionHistoryEntry : recent sessions
    ActiveLease --> ActiveSession : keeps in use
    _OwnedSession --> ActiveSession : once started
```

`ColabRuntimeManager` is the scheduler. A request calls `acquire()` and gets an `ActiveLease`; the GPU is not stopped for being idle while a lease is open. `_OwnedSession` follows each Colab session from the call that creates or finds it until its stop has finished, so that a cancelled start is still cleaned up. The states are explained in [runtime-states.md](runtime-states.md).

## `server.py`

```mermaid
classDiagram
    class PrewarmRequest {
        +agents
        +context
    }
```

`PrewarmRequest` is the body of `POST /admin/prewarm`. The endpoint passes its two values to `ColabRuntimeManager.prewarm()`. The chat and completion endpoints read their body as plain JSON, without a type of their own.
