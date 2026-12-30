# Benchmark protocol

The rules by which we compare models, so that every model is measured in the same way. Results are in [benchmarks.md](benchmarks.md). `scripts/benchmark.py` follows these rules.

There are five parts: coding ([#32](https://github.com/BurakErguvn/colab-serve/issues/32)), research ([#33](https://github.com/BurakErguvn/colab-serve/issues/33)), writing ([#34](https://github.com/BurakErguvn/colab-serve/issues/34)), creativity ([#35](https://github.com/BurakErguvn/colab-serve/issues/35)), and quantum physics and programming ([#36](https://github.com/BurakErguvn/colab-serve/issues/36)). Their tasks and graders are added one by one; [coding](#coding) is ready.

## Conditions

| The same for every model | The default of colab-serve for that model |
|---|---|
| Tasks and their order | Quant |
| Seed (31, unless a task sets its own) | Number of slots and context per slot |
| Token limit of the part | Sampling, as the authors recommend |
| GPU type: L4 | Thinking level |
| Thinking limit: 16,384 tokens, the default of colab-serve | |
| English prompts | |

- **The repetition penalty is off.** It damages code ([#24](https://github.com/BurakErguvn/colab-serve/issues/24)).
- **As many requests at the same time as the model has slots**: 2 for Qwen4, 4 for Nemotron and Muse. This is how the model is used in practice. Seconds per answer can therefore only be compared together with the number of requests.
- **A run cannot be repeated exactly.** Even with the same seed, requests that run at the same time can change each other's answers.
- **Thinking:** the main result uses the default level of the model. Another level is a run of its own and an extra row, not a replacement.
- **The order of the tasks** follows the SHA-256 of their IDs. It is the same everywhere, and the first N tasks are a random sample.
- **llama.cpp:** a run keeps the release with which it started, even if it continues on another day. Models that are compared should use the same release. If they do not, the report says so.

## Answers

- **One answer per task.** No answer is asked for again because of its content, not even an empty or broken one.
- **Only an answer that was cut off is asked for again**, for example because the GPU was lost. It is not saved. A task that is cut off three times is given up and reported as "could not be answered".
- **Thinking stops at its own limit** of 16,384 tokens; the model gets a short closing sentence and then answers. This is not an error. A run keeps the thinking limit with which it started, and `report` warns if two runs used different ones.
- **The token limit of the part includes thinking.** An answer that reaches it counts as wrong, and the number of such answers is reported.
- The prompt and the limit together fit into a slot of 64K tokens.

## Grading and statistics

- Grading is a separate step after the GPU is closed.
- **Code written by a model runs only in a sandbox:** without network, without access to the home directory, and with limits for memory, time and the number of processes. If the sandbox cannot be set up, grading stops. The expected answers never enter the sandbox: the grader compares the results outside, so code cannot declare itself correct.
- **Right or wrong:** the score has a 95% Wilson interval. Two models are compared only on the tasks that both answered, with an exact two-sided McNemar test.
- **Scores that are numbers:** the interval comes from a bootstrap over the tasks (10,000 samples), and two models are compared with a paired sign-flip test.
- **We write that two models differ only if p < 0.05.** If a table compares k pairs, the threshold is 0.05/k. With 100 tasks, a difference of less than about 15 points usually cannot be shown.

## Pilot

Every full run starts with a pilot: the first 20 tasks, the same 20 for every model. It answers four questions:

1. Does the grader accept known correct solutions and reject known wrong ones?
2. How many tokens and seconds does an answer take, and what will the full run cost?
3. How many answers reach the token limit?
4. Do the tasks separate the models, or are they too easy or too hard?

The answers of the pilot count towards the full run, because the tasks were not chosen by their results. If the tasks, the prompt or the token limit change after the pilot, a new run begins.

## Coding

| | `coding` | `coding_quick` |
|---|---|---|
| Purpose | Separates the models | Quick check that a model writes working code |
| Tasks | 75 hard tasks from [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), January to April 2025 | The 164 tasks of [HumanEval+](https://github.com/evalplus/evalplus) v0.1.10 |
| Token limit | 24,576: the thinking limit plus 8,192 for the answer | 10,000 |
| Correct if | The program passes all public and hidden tests, with 6 seconds for each | The function returns the same as the reference solution for all base and extra inputs |

- **Five of the 80 hard tasks are left out** (`abc396_e`, `abc397_d`, `arc190_a`, `arc191_c`, `arc195_c`). They accept several correct answers, but their tests know only one.
- **The models may know the tasks.** All of them are public and older than the models. There are no tasks from after the knowledge cutoff, so we cannot measure how much this helps. Read the scores as a comparison between models, not as their ability to solve new problems.
- **Do not compare `coding` with published LiveCodeBench scores.** We use only hard tasks, one answer each, quantized models and a thinking limit. The choice of tasks alone matters a lot: one published model solves 76% of the 175 tasks in the same file, but 59% of our 75.
- **Answers can use only the Python standard library.** The prompt, which is that of LiveCodeBench, does not say so, and the grader of LiveCodeBench also accepts numpy. After grading, count the answers that failed because of this and report them with the result.
- **The older HumanEval+ results** in [benchmarks.md](benchmarks.md) used the same tasks, prompt, token limit and rules, but another seed, order and llama.cpp release. They are a rough reference. To say that a model is better than Qwen4, run Qwen4 with this protocol as well.
- **`check` tests the grader itself** with solutions whose result is known, before any GPU is used. For `coding` these are published answers of other models with the verdict of the official grader, for `coding_quick` the reference solutions and functions that return nothing. At least 98% of each kind must be judged as expected.

## Running it

A run needs Linux with systemd and a working colab-serve setup (`colab-serve check`). Reports work everywhere. Grading the coding parts, and `check`, need Linux with [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) and `/usr/bin/python3`. Grade runs that you want to compare on the same computer: another Python version counts as another grader.

```bash
export COLAB_SERVE_GOOGLE_CLOUD_PROJECT=<your project ID>

# Test the grader; this does not start a GPU
uv run python scripts/benchmark.py check --part coding

# Pilot, then its report with an estimate for the rest
uv run python scripts/benchmark.py run --part coding --preset nemotron-cascade-3-30b --max-cu 3.5 --tasks 20
uv run python scripts/benchmark.py grade <run folder>
uv run python scripts/benchmark.py report <run folder>

# The remaining tasks, with a higher limit
uv run python scripts/benchmark.py run --part coding --preset nemotron-cascade-3-30b --max-cu <limit>

# Compare two models
uv run python scripts/benchmark.py report <run folder> <other run folder>
```

- **`--max-cu` is required.** It is the limit in compute units for the whole run folder, not for one command: repeating a command does not raise it. The limit is converted to time with 3.0 CU per hour, a little more than the highest rate we have seen on an L4 (2.77). The balance is read every 5 minutes as well, and whichever shows the higher cost counts, also when the run continues later.
- **Running the same command again continues the run.** Answered tasks are not asked again. If a condition has changed, for example a prompt or the sampling, the command refuses to mix the answers.
- **Only an L4 is used.** If Colab has none, the command asks again every 4 minutes, up to 15 times, and never falls back to a more expensive GPU.
- **The GPU is closed when the run ends**, and the command checks that it is gone. A separate systemd timer and the service itself close it if the command crashes. The computer does not go to sleep during a run.
- **Exit codes of `run`:** 0 all requested tasks are answered; 1 it stopped early, run it again to continue, or tasks had to be given up; 2 it refused to start; **3 it could not confirm that the GPU is closed.** After a 3, or if the computer lost power during a run, use `uv run python scripts/benchmark.py close <run folder>` or close the runtime at https://colab.research.google.com.
- **`close` also ends a run that is still going**, even while it waits for a free GPU.
- **Your normal colab-serve cannot start a GPU during a run,** because Colab gives an account one GPU at a time. The run does not start if any GPU is already open, and it never closes a GPU that it did not start.

## Publishing a result

- Only a summary goes into [benchmarks.md](benchmarks.md). Answers and task sets stay outside the repository, in `~/.local/share/colab-serve/benchmarks`, because their licenses may not allow a copy.
- State what `report` prints: number of tasks, interval, tokens and seconds per answer, requests at the same time, quant, slots and context, llama.cpp release, sampling, dates, and cost.
- State how many answers reached the token limit, and how many tasks were started but not finished. Unfinished answers are mostly long ones, so the score can look better than it is.
- Agree on a limit for compute units before a live run.
