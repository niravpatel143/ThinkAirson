# AIRSON Nova

`thinkairson.integrations.nova` lets Nova run research in the background. It imports nothing from
Nova, writes nothing to Nova's files or databases, and keeps its own results only in memory.

**Nova itself has not been changed.** The code below is a proposal for Nova's side.

```python
import config
from core import emergency_stop
from thinkairson.integrations.nova import NovaResearch

research = NovaResearch(
    model=config.OLLAMA_MODEL,  # leave out to get quoted passages only, which is faster
    ollama_url=config.OLLAMA_URL,
    document_folders=config.DOCUMENT_FOLDERS,
)
emergency_stop.add_handler(research.stop)  # the Stop button, Esc and Ctrl+Alt+X


def start(question, files, response_queue, context):
    research.ask_to_queue(question, response_queue, documents=files, history=context.get_history())
    return "I'm looking into it."  # Nova says this at once; the answer follows by itself
```

`response_queue` is the queue the dashboard already polls. When the research is done it receives
`("system", report)`, which the dashboard shows, and `("response", text)`, which it shows and
speaks. Nothing runs on the GUI thread. Call `research.close()` when Nova closes.

Nova's `documents.search()` returns the paths of matching files, which fit `documents=`.

## Your own display

`ask()` calls `on_done` with a `NovaReply`:

| Field | Use |
| --- | --- |
| `status` | `answered`, `nothing_found`, `cancelled`, `failed` or `unclear` |
| `spoken` | One or a few short sentences without links or markup |
| `text` | The full Markdown report |
| `card` | Plain values for a dashboard: headline, sources, warnings, next steps |
| `result` | The complete `ResearchResult` |

`on_progress` receives stage, message and a count. Both callbacks run on a background thread, so
put their data in a queue instead of touching widgets.

## Offline and online

Research is offline unless you pass both `online` settings and `is_online`:

```python
NovaResearch(
    online={"search_provider": "searxng", "searxng_url": "http://127.0.0.1:8080"},
    is_online=web_research_allowed,  # returns True only while the owner allows it
)
```

Nova has no switch for this today. Its "cloud help" switch allows one message to go to Claude after
a yes, which is a different permission, so add a separate one. `is_online` is asked again while an
online request runs, and the request is cancelled if it says no. If it raises, the answer is no.

## Conversation

`history` only helps with questions such as "What does it cost?". The words of the previous topic
are added to the question, and the report says so. This is simple word matching for English, so it
can pick the wrong topic. Online, earlier conversation is never used, because the question goes to
a search engine. The person is asked for the full question instead.
