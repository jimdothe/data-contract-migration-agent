# Contributing to DCMA

For a small first change, reproduce a schema edge case with synthetic SQL and a failing test. Include the expected model classifications and the evidence you used to reach them.

```sh
uv sync --locked --extra mcp --extra iceberg
uv run --extra mcp --extra iceberg pytest -q tests/test_demo.py tests/test_iceberg.py
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
node --check demo/app.js
```

The demo tests need no private data or model. Some Iceberg integration tests use the [prepared fixtures](docs/development.md#local-setup-and-checks). For the full suite, follow that guide, then run `uv run --extra mcp --extra iceberg pytest -q`. Use `docker compose up --build --wait` and `python3 scripts/smoke_demo.py` for container changes.

## Pull requests

- Explain the request, observed behavior and expected review. Add regression coverage for unresolved evidence as well as the successful path.
- Keep private databases, tokens, local histories and model weights out of commits. Use a synthetic reproduction for bug reports.
- Preserve frozen benchmark labels. Report new experiments separately and distinguish rules classification from model output validity.
- For demo changes, [regenerate the recorded examples](docs/ci.md#refresh-the-interactive-demo) and verify the browser view.

Read the [security boundaries](docs/security.md) and [development workflow](docs/development.md) before changing database access. Please use GitHub private vulnerability reporting where available for security issues. Avoid posting sensitive details publicly.
