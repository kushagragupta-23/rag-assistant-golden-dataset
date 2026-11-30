# Security Policy

## Reporting a vulnerability

Please do not open public issues for security vulnerabilities. Report them privately to the repository owner through GitHub Security Advisories or the contact listed in the README.

## Supported versions

Security fixes are applied to the latest `main` branch. Older commits are not guaranteed to receive patches.

## Secrets and credentials

- Never commit API keys, GitHub tokens, Hugging Face tokens, OAuth secrets, or `auth.json` files.
- Use environment variables or a local credential helper for sensitive values.
- `.env`, `.env.*`, and local auth stores are ignored by `.gitignore`/`.dockerignore`.

## Production checklist

- Run `pytest -v` before release.
- Build the Docker image and verify `/health` returns `200`.
- Confirm no secrets are present in `git status`, Docker contexts, or CI logs.
