# Contributing to colab-serve

Thank you for your interest in contributing to **colab-serve**!

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/BurakErguvn/colab-serve.git
   cd colab-serve
   ```
2. Install dependencies with [`uv`](https://docs.astral.sh/uv/):
   ```bash
   uv sync --extra dev
   ```
3. Run the test suite (runs 100% locally with mock backends — zero Colab credits used):
   ```bash
   uv run pytest -v
   ```

## Guidelines

- Keep all unit and integration tests **offline and deterministic** using `FakeRuntimeBackend` / mock servers. Never require live Google Colab credentials or GPU credits in CI tests.
- Always pass `stdin=asyncio.subprocess.DEVNULL` when invoking `colab` CLI commands so unauthenticated environments never hang.
- Ensure any newly created Colab session is cleaned up in `try/finally` blocks on failure to prevent leaked compute-unit consumption.
- Update `README.md`, `README_TR.md`, and `CHANGELOG.md` when adding user-facing flags or features.

## Pull Request Checklist

- [ ] Tests added or updated and `uv run pytest -v` passes with zero warnings.
- [ ] `uv run colab-serve --help` exits cleanly.
- [ ] Diagrams in `docs/model/` match the change and `uv run python scripts/check_model.py` passes.
- [ ] No secrets, tokens, or personal config paths committed.
- [ ] Clear PR description explaining the motivation and behavior change.
