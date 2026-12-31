# API reference

Everything here can be imported from `thinkairson` unless a module is named. Type hints and
docstrings hold the details. Before 1.0, minor versions may change the API; see the changelog.

## `ThinkAirson(config=None)`

`config` is a mapping or a `ThinkAirsonConfig`. Use it as a context manager, or call `close()`.

| Method | Returns |
| --- | --- |
| `research(question, documents=, urls=, depth=, research_id=, on_progress=)` | `ResearchResult` |
| `plan(question, depth=)` | `ResearchPlan` |
| `verify(claims, documents=, urls=, research_id=, on_progress=)` | `VerificationReport` |
| `compare(options, criteria, documents=, urls=, budget=, research_id=, on_progress=)` | `ComparisonResult` |
| `analyze(documents=, kinds=, summary_sentences=)` | `AnalysisResult` |
| `summarize(documents=, max_sentences=)` | `AnalysisResult` |
| `add_documents(documents)`, `clear_documents()` | The loaded documents; nothing |
| `cancel(research_id)` | Whether it was running |
| `get_report(id, format="markdown")` | Text. Formats: `markdown`, `html`, `json` |
| `get_result(id)` | Any stored result |
| `get_research(id)` | A stored `ResearchResult` |
| `list_research(limit=)`, `search_memory(query, limit=)` | Summaries, with `kind` |
| `list_sources(limit=)` | Sources used so far |
| `delete_research(id)`, `clear_history()` | What was deleted. This is permanent |
| `register_provider(p)`, `provider_health(name=)` | Connect and check a model |
| `register_search_provider(p)`, `search_health()` | Connect and check a search service |

`documents` accepts file paths and `Document` objects. A plain string is always a path; use
`Document.from_text(text, title=)` for text.

`on_progress` receives `ProgressEvent` objects on the thread doing the work.

## Results

Every result has `id`, `status`, `evidence`, `sources`, `limitations`, `errors` and `metadata`, and
`raise_for_status()`. Ids in `evidence_ids` refer to `evidence`, whose `source_id` refers to
`sources`. `Evidence.quote` is verbatim.

- `ResearchResult`: `question`, `answer`, `summary`, `understanding`, `plan`, `findings`, `claims`,
  `risks`, `conflicts`, `comparison`, `recommendations`, `action_plan`, `assumptions`,
  `unanswered_questions`
- `VerificationReport`: `claims`, `conflicts`, `counts`
- `ComparisonResult`: `comparison`, `recommendations`

## Errors

All derive from `ThinkAirsonError`. Bad arguments and settings raise at once. Problems during a run do
not raise: they are in `status` and `errors`.

| Exception | Cause |
| --- | --- |
| `ConfigurationError` | A setting is wrong, or the mode does not allow it |
| `InputError` | An argument is wrong, or an id is unknown |
| `DocumentProcessingError` | A file cannot be read |
| `ProviderError`, `ProviderTimeoutError`, `InvalidOutputError` | The model failed |
| `RetrievalError` | A page or search failed |
| `StorageError` | The history database failed |
| `OfflineViolationError` | Provider code tried to use the network in offline mode |
| `CancellationError`, `ThinkAirsonTimeoutError`, `ResearchError` | Raised by `raise_for_status()` |

## Settings

Pass them to `ThinkAirson({...})`, or set `THINKAIRSON_<NAME>` and call `ThinkAirsonConfig.from_env()`.

| Setting | Default | Meaning |
| --- | --- | --- |
| `mode` | `offline` | `offline`, `hybrid` or `online` |
| `provider` | none | Registered provider to use. None means extractive, no model. |
| `model` | none | Model name passed to the provider. |
| `ollama_url` | `http://127.0.0.1:11434` | Used when `provider` is 'ollama'. |
| `ollama_allow_cloud_models` | `False` | Permit Ollama models that send prompts to ollama.com. |
| `openai_api_key` | none | Used when `provider` is 'openai'. from_env also accepts OPENAI_API_KEY. |
| `compatible_url` | none | Used when `provider` is 'openai-compatible'; ends in /v1. |
| `compatible_api_key` | none | Key for `compatible_url`, if it needs one. |
| `compatible_is_local` | `False` | Promise that the server at `compatible_url` runs on this machine and does not forward prompts, so that offline mode may use it. |
| `max_output_tokens` | `1024` | Length limit for each model reply |
| `max_prompt_chars` | `12000` | Evidence is cut to fit this |
| `provider_timeout_seconds` | `120.0` | Per model call |
| `max_retries` | `1` | For temporary provider failures only |
| `retry_backoff_seconds` | `1.0` | Doubles with every retry |
| `max_concurrent_llm_calls` | `1` | Per engine |
| `research_timeout_seconds` | `300.0` | Per run |
| `max_tasks` | `24` | Tasks in one plan |
| `max_evidence` | `20` | Passages gathered to answer. Checks and comparisons may add a few more. |
| `max_question_chars` | `4000` | Longer questions are refused |
| `planner` | `rules` | 'model' asks the configured provider to split the question. |
| `max_iterations` | `2` | Search rounds. Later rounds only fill gaps. |
| `search_provider` | none | Registered search provider, such as 'searxng'. |
| `searxng_url` | `http://127.0.0.1:8080` | Used when `search_provider` is 'searxng'. |
| `max_web_pages` | `8` | Pages read per research. |
| `max_page_bytes` | `3000000` | Per web page |
| `web_timeout_seconds` | `15.0` | Per web page or search |
| `web_cache_seconds` | `900.0` | In-memory reuse of searches and pages. |
| `respect_robots` | `True` | Skip search results whose robots.txt disallows us. |
| `verifier` | `rules` | 'model' also asks the configured provider to judge each statement. |
| `max_claims` | `20` | Statements checked per run. |
| `stale_after_days` | `730` | Older dated sources count as outdated. |
| `max_documents` | `200` | Per run, and in the collection |
| `max_document_bytes` | `10000000` | Per file |
| `max_extracted_chars` | `20000000` | Text taken from one file |
| `max_pdf_pages` | `2000` | Per PDF |
| `chunk_chars` | `1000` | Size of searched passages |
| `allowed_directories` | none | If set, only files inside these directories may be read. |
| `database_path` | none | SQLite file for research history. None keeps it in memory. |
| `retention_days` | none | Delete older research. None keeps everything. |
| `max_stored_results` | `32` | History size when no database_path is set. |

## Other modules

- `thinkairson.jobs`: `JobManager`, for background runs
- `thinkairson.providers`: `LLMProvider` and the built-in providers
- `thinkairson.web`: `SearchProvider`, `SearchHit`
- `thinkairson.server`: `create_app`, `ServerSettings`. See [server.md](server.md)
- `thinkairson.integrations.nova`: `NovaResearch`. See [nova.md](nova.md)
- `thinkairson.integrations.langgraph`: `research_node`, `verify_node`
- `thinkairson.logs`: `JsonFormatter`, for logs without questions or document text

Names that start with an underscore are internal.
