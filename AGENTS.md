## Rules for this Repository

1. **Install dependencies**: Use `uv sync --locked` for the shared development environment.
2. **Lint and format after changes**: Run `uv run ruff check . --fix` and `uv run ruff format .`. Verify with `uv run ruff check .` and `uv run ruff format --check .`.
3. **Check types**: Run `uv run ty check`. The baseline records diagnostics that predate the migration; do not expand it to hide new errors. When fixing an existing diagnostic, use `uv run ty check --update-baseline` and review the diff.
4. **Test your changes**: Use `uv run pytest --benchmark-skip` to verify everything works. Run benchmarks separately when relevant.
5. **Add tests for new features**: Write tests for any new functionality you add.
6. **Use uv for running commands**: Always prefix commands with `uv run` when running examples or scripts.
