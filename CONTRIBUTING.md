# Contributing to `causa`

Thank you for your interest in contributing to `causa`!

## Design Principles

1. **Shared Core Abstractions**: Every feature must build on `CausalNode`, `CausalGraph`, `Contract`/`Verdict`, and `InsightEngine`. Avoid parallel, disconnected tracking structures.
2. **Zero-Dependency Core**: `causa.core`, `causa.trace`, `causa.contracts`, `causa.insight`, and `causa.storage` must remain pure Python stdlib. Framework integrations belong in `causa.adapters` with lazy/optional imports.
3. **Strict Typing & Docstrings**: All public APIs must have complete type annotations (`mypy --strict` clean) and concise docstrings.
4. **Determinism First**: Any hashing, serialization, or graph traversal must be deterministic across runs.

## Development Setup

```bash
cd causa
python -m venv .venv
.venv\Scripts\activate  # or source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Pull Request Checklist

- [ ] Tests added/updated in `tests/` and `pytest` passes
- [ ] `ruff check src tests` passes
- [ ] `mypy src` passes
- [ ] Public API changes documented in docstrings and `README.md` if applicable
