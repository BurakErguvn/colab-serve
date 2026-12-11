"""Allow `python -m colab_serve` execution."""

from colab_serve.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
