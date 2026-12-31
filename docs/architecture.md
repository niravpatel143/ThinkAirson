# Architecture

## Starting point

The repository was empty when work began, so there was no code to preserve.

## Flow

```
question -> understanding -> planning -> search -> read pages -> retrieval -> risk scan
                                           ^                         |        |
                                           +---- gaps, if allowed ---+        v
                              recommendation <- statement checks <- synthesis
```

Search and page reading run only when a search provider is configured. Retrieval and synthesis
record every citation through `EvidenceLedger`. Synthesis uses an `LLMProvider` if there is one.

| Module | Responsibility |
| --- | --- |
| `engine` | Public API, input checks, run registry, result assembly |
| `config`, `models`, `exceptions` | Contracts |
| `understanding`, `planning`, `facets` | Rule-based decomposition into tasks |
| `documents`, `text` | File checks, chunks, sentences, stemming |
| `formats` | PDF, DOCX, CSV and JSON extraction |
| `web.search` | Search provider contract and SearXNG |
| `web.http` | SSRF-safe fetching, robots.txt, caching |
| `web.pages` | HTML and other responses to `Document` |
| `web.gather` | Ranks, deduplicates and reads results for one run |
| `storage` | SQLite history, migrations and memory search |
| `netguard` | Blocks non-loopback sockets in offline mode |
| `retrieval` | BM25 index and `EvidenceLedger` |
| `analysis` | Extractive summary and vocabulary-based passages |
| `synthesis` | Prompt building, citation checks, extractive answers |
| `claims` | Compares one statement with one sentence: wording, amounts, years, negation |
| `verification` | Finds passages for statements, sets their status, finds conflicts |
| `quality` | Source type and age |
| `comparison` | Scores options and recommends the best measured one |
| `recommendation` | Model advice and follow-up steps |
| `intake` | State and web lookup shared by all runs |
| `workflow` | Runs a plan and keeps partial state |
| `execution` | Cancellation, deadlines, progress, bounded calls |
| `jobs` | Background threads, queue and job states |
| `server` | Optional HTTP API |
| `integrations.nova` | Adapter for a desktop voice assistant |
| `providers` | Provider contract, registry, retries, structured output |
| `integrations.langgraph` | Steps for LangGraph graphs |
| `report`, `html`, `logs` | Rendering and logging |

## Decisions

- **A model is optional.** With none configured, answers are quoted passages. This keeps the
  package useful offline and gives a truthful fallback when a model fails.
- **One evidence ledger.** Only `EvidenceLedger` issues ids, and each quote equals
  `text[char_start:char_end]`. A citation therefore cannot be made up by a model.
- **Raise for bad input, report for bad runs.** Invalid arguments and configuration raise.
  Failures while running set `status` and `errors`, so partial work is kept.
- **Plans are lists in execution order.** A task may depend only on earlier tasks, which rules out
  cycles without a graph library. There are no open-ended loops.
- **Providers must declare locality.** There is no default, because offline mode depends on it.
- **One storage path.** Without `database_path` the same SQLite code runs in memory.
- **Memory search uses our own term table**, not SQLite FTS, so it stems words exactly as document
  retrieval does and works on builds without FTS5.
- **`research_preferences` and `research_feedback` tables do not exist yet**, because nothing would
  read them. Migrations can add them when a feature does.
- **DOCX and Ollama use the standard library**, which keeps the install small.
- **Snippets are never evidence.** Search results only decide which pages to read.
- **Plan revision fills gaps only.** After retrieval, tasks with no evidence may get one more
  search, within `max_iterations` and `max_tasks`. Hybrid mode uses the same step to decide
  whether to go online at all.
- **Some unreadable pages are normal.** They are listed in `limitations` and replaced by the next
  result. The run is an error only if no page could be read.
- **Results are ranked by reciprocal rank fusion**, with at most two pages per site.
- **Checking is strict by design.** A sentence supports a statement only if it has every content
  word, close together, with matching amounts and years. A false 'supported' is worse than a missed
  one. The rules were tuned on real pages, then tested on pages they had not seen.
- **A model cannot overrule amounts.** With `verifier="model"`, a passage that the rules say
  contradicts a statement can at most make it `partially_supported`.
- **No trust score for sources.** They get a type and an age with reasons. The type only breaks
  near ties in passage order and lowers evidence `strength`.
- **Identical sentences count once**, because copied text is not independent evidence.
- **Unscored is a valid outcome.** A comparison never fills in a missing score, and totals use only
  criteria that every option has.
- **History keeps one table of runs with a `kind`**, so checks and comparisons share search, retention
  and deletion with research.
- **HTML is made from the Markdown report**, by a converter that reads only that report. The two
  formats cannot differ, and text is escaped in one place.
- **An OpenAI-compatible server is a network provider, even on this computer**, because it may
  forward prompts. The user can declare otherwise.
- **Parameters a server refuses are dropped one at a time and remembered**, because servers with the
  same API accept different ones.
- **LangGraph steps are plain functions**, so no LangGraph import is needed.
- **Jobs are threads in one process.** That needs no broker and suits a desktop or a small server.
  Jobs are lost on restart; finished research survives if `database_path` is set.
- **The server takes text, not paths**, so a client can never read the server's files.
- **Requests are checked before they are parsed.** One small ASGI layer handles host, key, rate and
  size, so no endpoint can forget them.
- **The Nova adapter receives callables and plain values.** It never imports Nova, which keeps
  ThinkAirson independent and lets the adapter serve similar assistants.
- **Missing features are absent**, not stubbed.
- **`ThinkAirsonTimeoutError`** is used instead of `TimeoutError` to avoid shadowing the built-in,
  which it also subclasses.

## Not built

- **Embedding search.** It would find passages that use other words, at the cost of a model and slow
  indexing on ordinary PCs. The likely place is a second ranking next to BM25 in `retrieval`.
- **PDF export and OCR.** Both need large dependencies. Printing the HTML report gives a PDF.
