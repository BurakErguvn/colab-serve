# Benchmarks

Results of the models that we have run live on Colab GPUs. Every number was measured. Presets that are not listed have not been run live yet.

| Model | GPU | Quant | Speed, 1 request | HumanEval+ | Cost |
|---|---|---|---|---|---|
| [Qwen4-35B-A3B](#qwen4-35b-a3b) | L4 | `UD-IQ4_XS` | 42 tok/s | 91% (thinking `high`) | about 2.7 CU/hour |
| [gpt-oss-20b](#gpt-oss-20b) | L4 | `Q4_K_M` | not measured | not measured | not measured |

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

Measured on 2026-12-23 with llama.cpp b13649, thinking `high` and the defaults of that day, which included the repetition penalty. These speeds have not been measured again without it. MTP is speculative decoding; colab-serve does not turn it on.

One request at a time, 2 slots of 64K. Short prompts: average of three answers, 45-82 prompt tokens and 600 generated tokens each. Long prompt: one answer, 200 generated tokens.

| MTP depth | Short prompt | 17K-token prompt |
|---|---|---|
| off | 42.4 tok/s | 42.2 tok/s |
| 1 | 47.0 tok/s | 47.1 tok/s |
| 2 | 47.4 tok/s | 44.3 tok/s |
| 3 | 47.8 tok/s | not measured |

The first token arrived after 0.3-1 s for short prompts and after 8 s for 17K tokens.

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

## gpt-oss-20b

Run on 2026-12-23 with the L4 settings of the preset: `Q4_K_M`, 4 slots of 64K context, thinking `medium`, llama.cpp b13649. L4 is also the first GPU that colab-serve requests for this model. T4, which it uses if no L4 is available, has not been tested.

- It was ready 109 s after the request, 44 s of which was the model download.
- It answered requests, and colab-serve reconnected to it after the service was killed. Speed and answer quality have not been measured.

## Adding a result

Only add numbers from a live run. State the date, GPU, quant, slots and context, llama.cpp version, thinking level, number of samples, and what was not tested.
