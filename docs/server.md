# HTTP server

```
pip install "thinkairson[server]"
thinkairson-server --documents proposal_a.md proposal_b.md
```

It listens on `127.0.0.1:8765`. Engine settings come from `THINKAIRSON_*` variables and server
settings from `THINKAIRSON_SERVER_*`. To embed it in your own program:

```python
from thinkairson.server import create_app

app = create_app({"mode": "offline"}, {"api_key": "at-least-16-characters"})
```

Run one process only. Jobs and rate limits live in memory, so several processes would not see each
other's jobs.

## Endpoints

| Request | Answer |
| --- | --- |
| `POST /research` | 202 and a job. Body: `question`, `depth`, `documents`, `urls` |
| `POST /research/verify` | 202 and a job. Body: `claims`, `documents`, `urls` |
| `POST /research/compare` | 202 and a job. Body: `options`, `criteria`, `budget`, `documents`, `urls` |
| `POST /research/plan` | The plan. Body: `question`, `depth` |
| `POST /research/analyze` | The passages. Body: `documents`, `kinds`, `summary_sentences` |
| `GET /research/{id}/status` | The job: `state`, `outcome`, `stage`, `completed`, `total`, `error` |
| `GET /research/{id}` | The result, or 202 and the job while it is not finished |
| `GET /research/{id}/report` | The research report in Markdown, or `?format=html` |
| `POST /research/{id}/cancel` | Asks a job to stop |
| `DELETE /research/{id}` | Permanently deletes a finished result |
| `GET /health` | Status and version. Needs no key |

A job `state` is `queued`, `running`, `finished`, `cancelled` (before it started) or `failed`.
`finished` only means there is a result: check `outcome`, which is the status of the run itself.

`documents` holds text, as `{"text": "...", "title": "...", "type": "text"}`. Leave it out to use
the files the server was started with. There is no way to name a file on the server or to upload a
PDF. The full schema is at `/openapi.json`; see [the client example](../examples/http_client.py).

Errors look like `{"error": {"type": "InputError", "message": "..."}}`.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `THINKAIRSON_SERVER_API_KEY` | none | At least 16 characters. Sent as `X-API-Key` or `Authorization: Bearer` |
| `THINKAIRSON_SERVER_ALLOWED_HOSTS` | this computer, or any with a key | Accepted `Host` names |
| `THINKAIRSON_SERVER_CORS_ORIGINS` | none | Websites whose scripts may call the API |
| `THINKAIRSON_SERVER_MAX_REQUEST_BYTES` | 2000000 | Larger requests get 413 |
| `THINKAIRSON_SERVER_SUBMISSIONS_PER_MINUTE` | 30 | Per client address |
| `THINKAIRSON_SERVER_READS_PER_MINUTE` | 300 | Per client address |
| `THINKAIRSON_SERVER_WORKERS` | 1 | Jobs run at the same time |
| `THINKAIRSON_SERVER_MAX_QUEUED` | 20 | Further jobs get 503 |

## Security

- Without a key, `thinkairson-server` refuses to listen on anything but this computer. Any program
  on the computer can still use it.
- There is one key and no user accounts. Everyone with the key can read and delete every result.
- It speaks plain HTTP. Put a TLS proxy in front of it for use over a network. All clients then
  share one rate limit, because they arrive from the proxy's address.
- Clients cannot change the mode, model or limits.
