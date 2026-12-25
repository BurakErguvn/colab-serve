# Components

colab-serve runs on your own computer. Only the model runs on Google Colab.

```mermaid
flowchart TB
    client["Client<br/>coding agent, script, curl"]

    subgraph local["Your computer"]
        api["Local API<br/>server.py"]
        scheduler["Scheduler<br/>scheduler.py"]
        driver["Colab driver<br/>colab_driver.py"]
        bridge["Colab API bridge<br/>colab_api_bridge.py"]
        tunnel["SSH tunnel<br/>ssh process"]
    end

    colabapi["Colab API<br/>colaboratory.googleapis.com"]

    subgraph vm["Colab GPU VM"]
        bootstrap["Bootstrap script<br/>remote_bootstrap.py"]
        llama["llama-server"]
    end

    client -->|"1. OpenAI request"| api
    api -->|"2. acquire a GPU"| scheduler
    scheduler -->|"3. start or stop a session"| driver
    driver -->|"4. create, list or delete a VM"| bridge
    bridge -->|"5. HTTPS"| colabapi
    driver -->|"6. colab CLI: upload and run the script"| bootstrap
    bootstrap -->|"7. install and start"| llama
    driver -->|"8. open"| tunnel
    api -->|"9. forward the request"| tunnel
    tunnel -->|"10. local port to VM port"| llama
```

Steps 3 to 8 happen only when no GPU is running. Otherwise the request goes from step 2 straight to step 9. After a crash, a session that is still running is adopted instead: the bridge finds it and fetches a fresh connection token, then only step 8 is needed. The answer returns through the tunnel and the local API to the client, as a stream if the client asked for one.

- **Local API** accepts OpenAI requests (Chat Completions, Completions, Responses) and Anthropic Messages requests, all of which `llama-server` understands itself. It estimates how much context each one needs, and asks the scheduler for a GPU. A prompt that is certainly too long for every GPU is refused with status 400 before that; in doubt, `llama-server` decides, because it counts the real tokens. It holds a lease on that GPU until the answer is complete or the client leaves. When the client leaves, it also closes the connection to `llama-server`, which then stops working on the request. If a streaming client would otherwise receive nothing for 10 seconds, it gets a sign of life that its protocol allows: a comment, a `ping` or a `keepalive` event. The first one commits the response to status 200, so a later failure, such as no GPU being available, arrives as an error event inside the stream. If the connection to the GPU is lost during a streamed answer, the client gets an error event as well. If no connection could be made because the tunnel had just died, it asks the scheduler for a GPU again, which reopens the tunnel, and sends the request once more. A request that may have reached `llama-server` is never sent again. It reads the timings that `llama-server` adds to each answer, and `/admin/status` asks it for its slots, so that speed and prompt cache hits are visible.
- **Scheduler** decides when to start and stop a GPU, and which one to request. A running GPU is not replaced by a larger one; requests that find all slots busy wait inside `llama-server`. It never talks to Colab directly. Its states are in [runtime-states.md](runtime-states.md).
- **Colab driver** turns those decisions into calls of the bridge, the `colab` CLI and `ssh`. It keeps a small record of every session it creates in `~/.local/state/colab-serve`, locked while the process runs. After a crash, the record shows which sessions belong to colab-serve and can be adopted or stopped. Other Colab sessions are never touched.
- **Colab API bridge** creates, lists and deletes VMs through the official [Colab API](https://developers.google.com/colab/api/reference/rest). It is a separate script that runs with the Python of the installed `colab` CLI, so that it can use the sign-in of that CLI. It writes the address and the one-hour token of a VM into the CLI's own session file, where `colab upload` and `colab ssh` read them; it does so again before every new tunnel. The bridge can be removed once the CLI uses the official API itself.
- **SSH tunnel** makes `llama-server` on the VM reachable at a port on your computer. That port accepts connections only from your own computer.
- **Bootstrap script** is stored as text inside `remote_bootstrap.py` and runs on the VM. It downloads `llama-server` from GitHub (the newest llama.cpp release, or the one chosen in the settings), checks its SHA-256, and downloads the model from Hugging Face. It prints a line when it starts to install, download and load, which the driver passes on to the scheduler.

## Where the code is

| Module | Purpose |
|---|---|
| `cli.py`, `__main__.py` | The `colab-serve` command. `status` and `stop` call the local API. |
| `service.py` | Installs colab-serve as a systemd or launchd user service |
| `server.py` | Local API |
| `models.py` | Adapts request bodies for `llama-server` and estimates the context they need |
| `scheduler.py` | Scheduler |
| `colab_driver.py` | Colab driver and SSH tunnel |
| `colab_api_bridge.py` | Colab API bridge; runs in the Python environment of the `colab` CLI |
| `session_records.py` | Records of the sessions created on this computer, and their locks |
| `remote_bootstrap.py` | Script that runs on the VM |
| `config.py` | Settings from the environment and `.env` |
| `catalog.py` | Known models and Colab GPUs |
| `tier_selector.py` | Works out which GPUs can run the model, and which of them to request first |
