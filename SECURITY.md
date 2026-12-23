# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| `0.2.x` | Yes       |
| `0.1.x` | No        |

## Security Considerations for Users

- **Local-only by default:** `colab-serve` binds to `127.0.0.1:8000` by default. If you bind to `0.0.0.0` or expose the proxy over a network/tunnel, set `COLAB_SERVE_API_KEY` to enforce Bearer token authentication on all `/v1/*` and `/admin/*` endpoints.
- **Credentials & tokens:** Never commit `.env` files, Hugging Face tokens (`COLAB_SERVE_HF_TOKEN`), or `~/.config/colab-cli/` tokens to version control.
- **SSH transport:** Traffic to the remote `llama-server` runs over an OpenSSH local port-forward tunnel via `colab ssh --proxy-mode`; `llama-server` on the Colab VM binds only to `127.0.0.1`.

## Reporting a Vulnerability

If you discover a security vulnerability, please **do not** open a public GitHub issue. Instead:

1. Report it privately via [GitHub Security Advisories](https://github.com/BurakErguvn/colab-serve/security/advisories/new), or
2. Email **erguvenburak.dev@gmail.com** with reproduction steps and impact details.

We will acknowledge receipt within 72 hours and coordinate a fix before public disclosure.
