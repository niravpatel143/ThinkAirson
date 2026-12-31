# Contributing

1. `pip install -e ".[dev,langgraph]"` in a virtual environment.
2. Add tests with every change. The default suite must not touch the network.
3. Before opening a pull request, run `pytest`, `ruff check .`, `ruff format --check .` and `mypy`.
4. Before a release, also run the tests against real services. Set `THINKAIRSON_TEST_OLLAMA_MODEL` to an
   installed model and `THINKAIRSON_TEST_SEARXNG_URL` to a SearXNG server. See
   [docs/releasing.md](docs/releasing.md).

Ground rules:

- No placeholder modules. If a feature is not finished, it is not in the public API.
- Evidence and source ids are created only by `EvidenceLedger`, and quotes stay verbatim.
- Failures appear in `status` and `errors`. They are never hidden behind a fallback.
- Scripted providers test our handling of replies. Do not present them as proof a model works.
