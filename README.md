# ThinkAirson

[![CI](https://github.com/niravpatel143/ThinkAirson/actions/workflows/ci.yml/badge.svg)](https://github.com/niravpatel143/ThinkAirson/actions/workflows/ci.yml)

A local-first Python research engine. It answers questions from your documents and, if you allow
it, the web. Every finding points to a verbatim quote and where it came from.

It works on its own and with any Python application. It does not need the AIRSON Nova assistant, for
which it has an optional adapter.

**Status: 0.7.0, alpha.** The API may still change before 1.0.

## What works today

- Offline research over text, Markdown, PDF, DOCX, CSV and JSON files, with no model required
- Web research through your own SearXNG server, reading the actual pages rather than snippets
- Task planning by rules or by a model, with bounded follow-up searches for missing topics
- BM25 keyword retrieval with verbatim evidence tied to a page, section, row or line
- Optional model-written answers through Ollama, OpenAI, any OpenAI-compatible server, or your own
  provider
- Statement checking against sources, with contradictions and outdated sources flagged
- Option comparison on your own criteria, and recommendations that respect a budget
- Extractive summaries, plus cost, risk, benefit and assumption passages
- Research history with keyword search, in memory or in a SQLite file you choose
- Markdown, HTML and JSON reports, progress events, cancellation, timeouts
- Background jobs, an optional HTTP server, an adapter for the AIRSON Nova assistant,
  and steps for LangGraph

## What does not exist yet

Search by meaning (embeddings), OCR, and PDF export. For a PDF, print the HTML report from a
browser.

## Install

Requires Python 3.11+. It depends on Pydantic and certifi. PDF files need the `pdf`
extra, and the HTTP server needs `server`.

```
pip install thinkairson
pip install "thinkairson[pdf,server]"
```

## Use

```python
from thinkairson import ThinkAirson

tw = ThinkAirson()
result = tw.research(
    "Compare the cost and risk of these proposals.",
    documents=["proposal_a.md", "proposal_b.md"],
)

print(result.status)
print(result.answer)
print(tw.get_report(result.id))
```

Without documents there is nothing to research, so the status is `insufficient_evidence`.

| Method | Purpose |
| --- | --- |
| `research(question, documents=, urls=, depth=, research_id=, on_progress=)` | Run research. Depth is `quick`, `standard` or `deep` |
| `plan(question, depth=)` | Show the plan without running it |
| `verify(claims, documents=, urls=)` | Check statements against sources |
| `compare(options, criteria, documents=, urls=, budget=)` | Score options on explicit criteria |
| `analyze(documents, kinds=)` | Extract summary, cost, risk, benefit and assumption passages |
| `summarize(documents, max_sentences=)` | Quote the most central sentences of each document |
| `add_documents(documents)` / `clear_documents()` | Manage a reusable in-memory collection |
| `get_report(id, format=)` | Render stored research as `markdown` or `html`, or export it as `json` |
| `search_memory(query)` | Find past research by keyword |
| `list_research()` / `get_result(id)` / `list_sources()` | Browse history |
| `delete_research(id)` / `clear_history()` | Permanently delete history |
| `cancel(id)` | Stop a run from another thread or the progress callback |
| `register_provider(provider)` / `provider_health()` | Connect and check a model |
| `register_search_provider(provider)` / `search_health()` | Connect and check a search service |

All methods, results and settings are in [docs/api.md](https://github.com/niravpatel143/ThinkAirson/blob/main/docs/api.md).

### Reading a result

Check `result.status`:

| Status | Meaning |
| --- | --- |
| `completed` | All steps ran |
| `partial` | Usable, but a step failed. See `result.errors` |
| `insufficient_evidence` | Nothing relevant found, so no answer is given |
| `cancelled`, `timed_out`, `failed` | Did not finish. `raise_for_status()` raises |

`completed` does not mean "correct". Findings marked `sourced` are quotations. Findings marked
`generated` were written by a model. Each one is checked, and the answer carries a warning when a
statement is contradicted, outdated, or found in no source. See `result.claims`.

Results also have `conflicts` (sources that disagree), `comparison`, `recommendations` and
`action_plan`.

## Check statements

```python
report = tw.verify(
    ["The service costs ₹40,000.", "Hosting is free."],
    documents=["proposal_a.md"],
)
for claim in report.claims:
    print(claim.status, claim.text, claim.explanation, claim.supporting_ids)
```

| Status | Meaning |
| --- | --- |
| `supported` | A sentence in a source says this. That does not make it true |
| `partially_supported` | Related, but something is missing or differs, or sources disagree |
| `contradicted` | A sentence gives another amount or year, or says the opposite |
| `unsupported` | No sentence was found that says this |
| `outdated` | Only old sources say this, or a newer one disagrees |
| `not_checked` | A question, advice, or beyond `max_claims` |

`strength` counts independent sources. It is not a probability.

By default the check compares wording, amounts, years and negation. It is strict, so true
statements in other words often come out as `partially_supported` or `unsupported`. In a check on
27 statements about four Wikipedia pages not used for tuning, none of the 12 true ones was
contradicted, but only 5 were `supported`. Of the 15 false ones, none was
`supported`, 7 were `partially_supported` and 8 `unsupported`. Treat it as a filter, not a judge.

Set `verifier` to `model` to also ask your model. It recognises other wordings, but its mistakes
come with it. It cannot turn a statement with a different amount into `supported`.

## Compare options

```python
result = tw.compare(
    ["proposal_a", "proposal_b"],
    ["startup_cost", "risk"],
    documents=["proposal_a.md", "proposal_b.md"],
    budget="₹50,000",
)
for option in result.comparison.options:
    print(option.rank, option.name, option.total, option.over_budget)
```

An option is a topic, or the name of a document. Scores run from 0 to 5, where 5 is best:

- `measured`: arithmetic on one quoted amount per option. Needs no model.
- `model`: a model's opinion of the quoted passages. Dropped if it cites nothing real.
- `unscored`: nothing comparable was found. It is never guessed.

Options are ranked only on criteria that every option has a score for. Use `Criterion` to set a
weight, or to say whether lower is better for a criterion ThinkAirson does not know.

## Search the web

ThinkAirson uses [SearXNG](https://docs.searxng.org), a free search server you run yourself. Its
JSON output is off by default, so add this to its `settings.yml`:

```yaml
search:
  formats: [html, json]
```

```python
tw = ThinkAirson(
    {
        "mode": "online",
        "search_provider": "searxng",
        "searxng_url": "http://127.0.0.1:8080",
    }
)
result = tw.research("What does rooftop solar cost in India?", depth="standard")
```

To read pages you choose, pass `urls=["https://..."]`. That needs no search server.

Your question is sent to SearXNG, which forwards it to public search engines. Text from your
documents is never sent. Pages behind a login or that need JavaScript cannot be read. Search
results whose `robots.txt` disallows automated readers are skipped.

To search your own data instead, subclass `SearchProvider` from `thinkairson.web`, declare it
`LOCAL`, and return `SearchHit` objects with `document` set. That also works offline.

Set `planner` to `model` to have your configured model split the question into searches.

## Use Ollama

```python
tw = ThinkAirson({"provider": "ollama", "model": "qwen2.5:0.5b"})
print(tw.provider_health())
```

A local Ollama server can forward prompts to ollama.com when a cloud model is selected. ThinkAirson
checks the model before sending a prompt and refuses cloud models. To allow them, set `mode` to
`hybrid` and `ollama_allow_cloud_models` to true.

## Use OpenAI or a compatible server

```python
tw = ThinkAirson(ThinkAirsonConfig.from_env(mode="hybrid", provider="openai", model="..."))
```

The key comes from `OPENAI_API_KEY` or `THINKAIRSON_OPENAI_API_KEY`. Your question and the quoted
passages are sent to OpenAI, which charges for them.

For LM Studio, vLLM, llama.cpp and other servers with the same API, set `provider` to
`openai-compatible` and `compatible_url` to an address such as `http://127.0.0.1:1234/v1`. They are
refused in offline mode unless you also set `compatible_is_local`, which is your promise that the
server does not forward prompts.

## Keep history

```python
tw = ThinkAirson({"database_path": "research.sqlite3", "retention_days": 90})
```

Without `database_path`, history is never written to disk and only the latest 32 results are kept.
With it, questions, answers, quotes and file paths are stored **unencrypted**. Whole documents are
not stored. ThinkAirson refuses to open a database that belongs to another application.

## Use it from another application

- **Python, without blocking:** `JobManager` in `thinkairson.jobs` runs work on background threads,
  with progress, cancellation and a queue limit. See
  [the example](https://github.com/niravpatel143/ThinkAirson/blob/main/examples/background_jobs.py).
- **Any language:** run `thinkairson-server` and call it over HTTP. See
  [docs/server.md](https://github.com/niravpatel143/ThinkAirson/blob/main/docs/server.md).
- **LangGraph:** `research_node` and `verify_node` in `thinkairson.integrations.langgraph`. See
  [the example](https://github.com/niravpatel143/ThinkAirson/blob/main/examples/langgraph_workflow.py).
- **AIRSON Nova and similar assistants:** `NovaResearch` in `thinkairson.integrations.nova` returns
  a short spoken answer, a full report and dashboard values. See [docs/nova.md](https://github.com/niravpatel143/ThinkAirson/blob/main/docs/nova.md).

## Connect another model

Subclass `LLMProvider`, declare whether it is local, and name it in the configuration:

```python
from thinkairson import ThinkAirson
from thinkairson.providers import (
    GenerationRequest,
    GenerationResponse,
    LLMProvider,
    ProviderHealth,
    ProviderLocality,
)


class MyModel(LLMProvider):
    name = "my-model"
    locality = ProviderLocality.LOCAL  # or NETWORK

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        text = ...  # call your model with request.system, request.prompt, request.json_schema
        return GenerationResponse(text=text)

    def health(self) -> ProviderHealth:
        return ProviderHealth(available=True)


tw = ThinkAirson({"provider": "my-model"})
tw.register_provider(MyModel())
```

If the model fails, you get quoted passages, status `partial`, and the error. ThinkAirson never
switches to another provider.

Very small models can reason badly even with correct evidence. In manual checks during
development, `qwen2.5:0.5b` returned valid, cited output, but once picked the more expensive of
two proposals. Check generated answers against their quotes.

## Modes

See [docs/offline.md](https://github.com/niravpatel143/ThinkAirson/blob/main/docs/offline.md) for what offline mode guarantees and what it does not.

- `offline` (default): network providers and Windows network paths are refused, and connections
  that provider code attempts to anything but this machine are blocked.
- `hybrid`: documents first. The web is searched only when they have nothing relevant for
  something you asked, and only if `search_provider` is set. Network model providers are allowed.
- `online`: always searches the web, and also uses your documents.

The connection block covers Python code running in the provider call. It is not a sandbox: a
provider that starts its own threads or processes can escape it.

## Limitations

- Retrieval matches words, not meaning. Stemming is English-only, and languages written without
  spaces are not segmented.
- Risk and cost detection uses vocabulary, so unusual wording is missed or misread.
- Checks and negation rules are for English.
- Web sources are sorted into types (such as institutional, self-published or promotional) from
  their address and wording. That does not show whether they are right.
- Model recommendations can be poor even when cited, especially from very small models.
- PDF: text only, no OCR, and tables lose their layout. DOCX: headers, footers, footnotes and text
  boxes are skipped. CSV: the first row must be the header.
- A 2 MB document takes several seconds on an ordinary PC.

## Develop

```
pip install -e ".[dev,langgraph]"
pytest
ruff check . && ruff format --check .
mypy
python -m build
```

Four tests against real services are skipped unless you set `THINKAIRSON_TEST_OLLAMA_MODEL` to an
installed model, or `THINKAIRSON_TEST_SEARXNG_URL` to your SearXNG server.

MIT licensed. See [SECURITY.md](https://github.com/niravpatel143/ThinkAirson/blob/main/SECURITY.md) and [CONTRIBUTING.md](https://github.com/niravpatel143/ThinkAirson/blob/main/CONTRIBUTING.md).
