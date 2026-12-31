# Security

Report vulnerabilities through [GitHub private vulnerability reporting](https://github.com/niravpatel143/ThinkAirson/security/advisories/new),
not in a public issue.

## Protections in this version

- Files: type allow-list, size limit, binary rejection, and an optional directory allow-list that
  is checked after resolving `..` and symlinks. Windows network paths are refused offline.
- DOCX files: any DTD is refused, which stops entity attacks, and unpacked size is capped. PDF
  pages and all extracted text are capped too.
- Web pages: only public internet addresses on ports 80 and 443 are contacted. Every redirect is
  checked again, and the connection goes to the exact address that was checked, which stops DNS
  rebinding. Certificates are verified. Time, size and unpacked size are capped. Scripts never
  run, and text hidden from human readers is dropped where the page marks it as hidden.
- Network: apart from web pages, ThinkAirson only connects to the model and SearXNG servers you configure.
  Proxies are ignored. Offline mode refuses network providers and Ollama cloud models, and blocks
  non-loopback connections and DNS lookups during provider calls.
- API keys: hidden in settings, errors and logs. They are sent only over https or to this computer,
  and `OPENAI_API_KEY` is only ever sent to OpenAI.
- History: off disk by default. Deleted rows are overwritten in the database file.
- Untrusted documents: text sent to a model sits inside a randomly named block, and the model is
  told not to follow it. Output must match a schema, and citations to unknown evidence are
  removed. The model has no tools.
- Model judgements: scores and advice without a real citation are dropped, and a model cannot mark a
  statement as supported when the quoted amount differs.
- Reports: HTML, links and images from documents are escaped. HTML reports contain no scripts, and a
  content policy stops them from loading anything. Only the list of sources has links.
- HTTP server: listens on this computer only unless an API key is set, and then checks the `Host`
  header, which stops DNS rebinding. Request size, request rate and queue length are limited. CORS
  is off. Clients cannot name server files or change settings, and never see where files are.
- Nova adapter: offline unless a callback allows otherwise at that moment. Earlier conversation is
  never sent to a search engine.
- Logs: identifiers, counts and timings only. Common credential formats in errors are masked.

## Known limits

- Prompt injection can still influence the wording of a model's answer.
- `allowed_directories` is unset by default, so any readable text file can be loaded. Set it when
  paths come from users.
- `ollama_url`, `compatible_url` and `searxng_url` may point to private addresses, so never take them from users.
- Text hidden through CSS classes or stylesheets is not detected as hidden.
- The history database is not encrypted.
- The HTTP server has one shared key, no user accounts and no TLS. See [docs/server.md](docs/server.md).
- PDF parsing runs in your process. Cancellation and time limits apply between pages, so one
  malicious page can still use a lot of CPU.
- Provider code runs with your application's permissions and is not sandboxed.
- Timed-out provider calls stop being waited on, but their thread runs until the call returns.
