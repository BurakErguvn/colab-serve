# Claude Code with colab-serve

[Claude Code](https://code.claude.com) speaks the Anthropic Messages API, which colab-serve offers at `/v1/messages`. Start colab-serve, then start Claude Code with these variables:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8000 \
ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_MODEL=qwen4-35b-a3b \
ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b \
CLAUDE_CODE_SUBAGENT_MODEL=qwen4-35b-a3b \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=65536 \
CLAUDE_CODE_MAX_OUTPUT_TOKENS=20480 \
CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1 \
CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000 \
claude
```

They apply only to this one start, so your normal Claude Code keeps its settings. The first request starts a GPU, which takes a few minutes.

| Variable | Why |
| :--- | :--- |
| `ANTHROPIC_AUTH_TOKEN` | Any text, unless you have set `COLAB_SERVE_API_KEY`; then use that key |
| `ANTHROPIC_MODEL` and the next two | colab-serve runs one model at a time. These send background tasks and subagents to it as well |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | Claude Code does not know the model and would assume a larger context. With this value it shortens the conversation in time |
| `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | Leaves room for an answer after the [thinking limit](../README.md#thinking-limit) of 16,384 tokens |
| `CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK` | Without it, Claude Code repeats a failed request, which can ask Colab for a GPU again |
| `CLAUDE_STREAM_IDLE_TIMEOUT_MS` | Waits up to 30 minutes for a GPU or a long answer. By default, Claude Code gives up after about 10 minutes and sends the request again |

Good to know:

- **The context is 64K tokens.** Claude Code alone starts with about 12,000. Each MCP server, plugin and long `CLAUDE.md` adds to that, and a setup with many of them does not fit at all. If you see "Prompt is too long" at the start, turn some of them off.
- **Set the thinking level with `/effort`.** Claude Code sends a level with every request, so model names such as `qwen4-35b-a3b:low` have no effect here. Choose the level before you start: if you change it in the middle of a conversation, Qwen4 has to read the whole conversation again.
- **You need a recent llama.cpp**, from 2026-10-21 or later. colab-serve installs the newest one unless you have set `COLAB_SERVE_LLAMA_CPP_VERSION`.
- Anthropic does not support Claude Code with models other than Claude. Expect features that depend on Claude models to be missing.
