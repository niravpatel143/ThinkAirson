# Changelog

This project uses [semantic versioning](https://semver.org). Before 1.0, minor versions may
change the API.

## 0.7.0 (2026-12-31)

The first public release. Earlier versions were never published.

- **Changed:** the project was called ThinkWise until now and is now ThinkAirson. The package, the
  import name, the main classes, the `THINKAIRSON_` settings and the `thinkairson-server` command
  are all new. Settings that start with `THINKWISE_` are ignored. Existing history databases still
  open. Older entries below use the new name.

## 0.6.0 (not published)

- Added the `openai` and `openai-compatible` providers. Both are optional and need `hybrid` or
  `online` mode, unless you declare a server on this computer as local.
- Added HTML reports: `get_report(id, format="html")`, and `?format=html` on the server.
- Added `thinkairson.integrations.langgraph`, with steps for LangGraph graphs.
- **Changed:** `verify()` and `compare()` results are now saved to history, as research is. Read them
  with the new `get_result()`. History entries have a `kind`. Databases are upgraded when opened, and
  older versions cannot open them afterwards.
- Security: very long hostile questions could keep the processor busy for seconds. Matching is now
  bounded.
- Added an API reference, and guides for offline mode and releasing.

## 0.5.0 (not published)

- Added `thinkairson.jobs`: background runs with progress, cancellation and a queue limit.
- Added an HTTP server (`thinkairson-server`, with the `server` extra).
- Added `thinkairson.integrations.nova`, an adapter for the AIRSON Nova assistant.
- The Nova adapter says which words of the question it did not find, or found only in a passage
  other than the one it reads aloud.
- Different amounts for things labelled differently, such as Proposal A and Proposal B, are no
  longer reported as sources that disagree.
- Common Hindi and Gujarati question words are ignored, also when typed in English letters.
- `ThinkAirsonConfig.from_env()` ignores `THINKAIRSON_SERVER_*` and `THINKAIRSON_TEST_*` variables.

## 0.4.0 (not published)

- Added `verify()`: checks statements against documents, pages and web search.
- Added `compare()`: scores options on criteria, with weights and a budget.
- Research now checks generated statements, warns in the answer, and reports conflicting sources,
  a comparison, recommendations and an action plan.
- Sources now have `quality`: a type, age and reasons. Pages' modified dates are used for age.
- New settings: `verifier`, `max_claims`, `stale_after_days`. `max_tasks` must now be at least 5,
  and at least 7 with web search.
- Models are now shown clearer evidence ids, which small models cite more reliably.
- "No risk" is no longer listed as a risk.
- Fixed: sentences ending in a number or a footnote mark were joined to the next one.
- Checks and comparisons may add a few passages beyond `max_evidence`.

## 0.3.0 (not published)

- Added `online` mode and web search through SearXNG, and `urls=` for pages you choose.
- `hybrid` mode searches the web only when your documents lack relevant passages.
- Added custom search providers and data sources, including local ones for offline mode.
- Added model-based planning (`planner="model"`) and bounded follow-up searches.
- Sources now carry `published_at` when the page declares it.
- Neighbouring DOCX paragraphs are now searched together.
- Changed the default `max_tasks` from 10 to 24, and `ProviderRegistry` now takes a provider type.
- New dependency: certifi.

## 0.2.0 (not published)

- Added the Ollama provider, which refuses cloud-hosted models by default.
- Added PDF (with the `pdf` extra), DOCX, CSV, TSV and JSON files. Evidence now has `page` and
  `record`.
- Added SQLite history: `database_path`, `retention_days`, `search_memory`, `list_research`,
  `get_research`, `list_sources`, `delete_research`, `clear_history`.
- Offline mode now blocks non-loopback connections made during provider calls.
- `LLMProvider.locality` may be set per instance. `GenerationRequest` gained `should_stop`.

## 0.1.0 (not published)

First foundation release: configuration, typed models, provider interface, question
understanding, planning, keyword retrieval with traceable evidence, optional model synthesis,
extractive analysis, and Markdown and JSON reports.
