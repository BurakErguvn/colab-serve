# Benchmarks

Results of the models that we have run live on Colab GPUs. Every number was measured. Presets that are not listed have not been run live yet.

| Model | GPU | Quant | Speed, 1 request | HumanEval+ | Cost |
|---|---|---|---|---|---|
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | L4 | `UD-IQ4_XS` | 55-61 tok/s | 91% (thinking `high`) | about 2.7 CU/hour |
| [Nemotron Cascade 3 30B](#nemotron-cascade-3-30b) | L4 | `IQ4_XS` | 84 tok/s | not measured | not measured |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) | L4 | `INT4-Q4_K` | 16 tok/s | not measured | not measured |

## Qwen4-35B-A3B

Measured on 2026-12-23 and 2026-12-24. L4 (23,034 MiB VRAM), `UD-IQ4_XS` with the Engram table in host RAM, `q8_0` KV cache, 2 slots of 64K context.

These are the settings with which colab-serve starts this model on L4 by default. The tests on 2026-12-23 set them through a custom tier, before they became the default. No A100 or G4 was available, so there are no results for them.

### Coding: HumanEval+

| Thinking | Repetition penalty | Correct | 95% interval | Tokens per answer, mean (median) | Seconds per answer, mean (median) |
|---|---|---|---|---|---|
| `off` | off | 113 of 130 (87%) | 80-92% | 217 (196) | 7 (7) |
| `low` | off | 111 of 130 (85%) | 78-90% | 399 (262) | 10 (7) |
| `high` | off | 118 of 130 (91%) | 85-95% | 622 (391) | 16 (10) |
| `low` | on | 97 of 130 (75%) | 67-81% | 615 (256) | 21 (9) |
| `high` | on | 100 of 130 (77%) | 69-83% | 1062 (441) | 35 (15) |

**The repetition penalty (DRY) damages code.** With it, 22 of 260 answers were not valid Python, for example `if y % 2 == :`. Without it, there were none. colab-serve used to add the penalty when thinking was on; it is now off by default ([#24](https://github.com/BurakErguvn/colab-serve/issues/24)). `COLAB_SERVE_ENABLE_ANTI_LOOP=true` turns it on again.

- The penalty was meant to prevent endless thinking. All 260 answers without it ended by themselves; the longest had 6157 tokens. Long agent sessions have not been tested.
- It also slows the model down: with two requests at a time, each ran at about 31 tok/s with the penalty and 41 tok/s without it, in the same session.
- With 130 tasks, the differences between `off`, `low` and `high` without the penalty are too small to be certain.
- Tasks: [HumanEval+](https://github.com/evalplus/evalplus) v0.1.10. The 164 tasks were asked in random order until the time ran out. The table covers the 130 tasks that were answered with all settings.
- One answer per task, two requests at a time, at most 10,000 tokens per answer, sampling defaults of colab-serve apart from the penalty.
- An answer is correct if it gives the same results as the reference solution for all base and extra inputs. The grader was our own, not the official one, so compare these scores with published ones with care.
- `low` and `high` without the penalty: 2026-12-24, llama.cpp b13689. The other rows: 2026-12-23, b13655.

### Speed

Measured on 2026-12-23 with llama.cpp b13649, thinking `high` and the defaults of that day, which included the repetition penalty. The tables have not been measured again without it. MTP is speculative decoding; colab-serve does not turn it on.

One request at a time, 2 slots of 64K. Short prompts: average of three answers, 45-82 prompt tokens and 600 generated tokens each. Long prompt: one answer, 200 generated tokens.

| MTP depth | Short prompt | 17K-token prompt |
|---|---|---|
| off | 42.4 tok/s | 42.2 tok/s |
| 1 | 47.0 tok/s | 47.1 tok/s |
| 2 | 47.4 tok/s | 44.3 tok/s |
| 3 | 47.8 tok/s | not measured |

The first token arrived after 0.3-1 s for short prompts and after 8 s for 17K tokens.

Through colab-serve without the penalty, which is the default now (2026-12-30, llama.cpp b13813): 55-61 tok/s for one request and 33-39 tok/s for each of two, in a short session with Claude Code and Codex. The answers had 31 to 1,855 tokens and the prompts up to 15K. New prompt text was read at about 490 tok/s.

Several requests at the same time, with MTP depth 3, 4 slots of 32K and a `q4_0` KV cache. One run per row, short prompts, 600 generated tokens each:

| Requests | Speed per request | Total speed |
|---|---|---|
| 1 | 47 tok/s | 45 tok/s |
| 2 | 29 tok/s | 57 tok/s |
| 4 | 18-19 tok/s | 69 tok/s |

"Total speed" includes the wait for the first token. The full data is in [issue #9](https://github.com/BurakErguvn/colab-serve/issues/9#issuecomment-7990490334).

Two prompts of about 64K tokens at the same time, with the default settings (2 slots of 64K, no MTP), 2026-12-23, llama.cpp b13663: both were answered correctly, and the memory was sufficient. The first token arrived after 32 s and 60 s.

### Start time and cost

- From the request to a ready model: 2.5-4.5 minutes in eight starts (2026-12-11 to 2026-12-24). About 90 s of that is the model download.
- Colab reported a rate of 2.73 compute units (CU) per hour. A 75-minute session used 3.3 CU, which fits. `colab-serve plan` still shows an estimate of 1.8.

## Nemotron Cascade 3 30B

Measured on 2026-12-24. L4 (23,034 MiB VRAM), llama.cpp b13688, `q8_0` KV cache, [mradermacher's i1 files](https://huggingface.co/mradermacher/Nemotron-Labs-Cascade-3-30B-A3B-i1-GGUF). Short prompts, 600 generated tokens per request, thinking on, sampling as the authors recommend, no repetition penalty.

| Quant | Slots x context | VRAM used | 1 request | 2 requests, total | 4 requests, total |
|---|---|---|---|---|---|
| `IQ4_XS` | 4 x 64K | 18,540 MiB | 84 tok/s | 104 tok/s | 125 tok/s (about 32 per request) |
| `Q4_K_S` | 2 x 64K | 21,668 MiB | 75 tok/s | 94 tok/s | not measured |

- The preset uses `IQ4_XS` on L4, because it is faster and has more slots. `--quant Q4_K_S` selects the other row. Whether its answers are better has not been measured.
- With a prompt of 14-16K tokens, the first token arrived after 5.9 s (`IQ4_XS`) and 7.2 s (`Q4_K_S`).
- Two prompts of about 60K tokens at the same time ran without an error on `IQ4_XS`. The first token arrived after 29 s and 55 s. Whether the answers were correct was not recorded.
- One simple tool call worked.
- Through colab-serve (2026-12-25, llama.cpp b13710): 85 tok/s for one request and 34 tok/s for each of four, 153 s from the request to the first token on a cold start, and three tool calls at the same time, each with a second turn that used the result.

[Limits of these measurements](#limits-of-the-nemotron-and-muse-measurements)

## Muse Glimmer 1.5 30B

Measured in the same session, with the same settings and [Meta's `INT4-Q4_K` file](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF).

| Setup | Slots x context | VRAM used | 1 request | 2 requests, total | 4 requests, total |
|---|---|---|---|---|---|
| Model only | 4 x 64K | 16,830 MiB | 16 tok/s | 29 tok/s | 54 tok/s (about 14 per request) |
| With the DFlash-2 draft model | 2 x 64K | 18,124 MiB | 27-38 tok/s | 42 tok/s | not measured |

- The preset uses the first row. colab-serve does not support draft models yet.
- With a prompt of 14-16K tokens, the first token arrived after 18 s.
- Two prompts of about 60K tokens at the same time ran without an error, without the draft model. The first token arrived after 97 s and 172 s. Whether the answers were correct was not recorded.
- Through colab-serve (2026-12-25, llama.cpp b13710): 14 tok/s for each of four requests, and 121 s from the request to the first token on a cold start. Three tool calls at the same time worked, each with a second turn that used the result, but at only about 8 tok/s per request. These answers were short, and the reason is not known.
- One simple tool call worked. There is an open llama.cpp issue about broken tool calls of this model in long sessions: [ggml-org/llama.cpp#35250](https://github.com/ggml-org/llama.cpp/issues/35250).

### Limits of the Nemotron and Muse measurements

- The numbers in the tables come from requests sent directly to `llama-server`. The runs through colab-serve were short, one per model.
- Answer quality has not been measured, and neither has A100 or G4.
- For Muse, all four thinking levels were tried through colab-serve on two easy puzzles. `low` thought the least and `medium` more; `high` and `xhigh` thought the most, with no clear difference between the two.
- Long agent sessions have not been tested.

## Adding a result

Measure new quality scores with the [benchmark protocol](benchmark-protocol.md). The results above are older than the protocol and do not follow it in every point.

Only add numbers from a live run. State the date, GPU, quant, slots and context, llama.cpp version, thinking level, number of samples, and what was not tested.
