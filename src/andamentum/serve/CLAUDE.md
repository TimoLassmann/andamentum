# andamentum.serve — notes for Claude

## Overview

`andamentum.serve` is a small HTTP server for another program on the same machine (the first caller is a home service that forwards calls for agents). It is a thin layer over the Python functions, with no logic of its own: every route calls one library function. Public surface: `create_app` and `ServeError` (`__all__`, served by a lazy `__getattr__` so `import andamentum.serve` works without the `serve` extra and the command can report it missing). Command: `andamentum-serve -o DIR [--port 8765] [--store PATH --embedding-model M --reranker-model R] [--searxng-url URL | --browser]`. Needs the `serve` extra (FastAPI, uvicorn).

## The shared secret

Every request, on every route, must send `Authorization: Bearer <secret>`; anything else is a 401 `{"error": ...}` with `WWW-Authenticate: Bearer`. The check is an HTTP middleware, so it runs before routing and body validation: an unknown route is a 401 too, and a refused request writes no record. The comparison is `hmac.compare_digest` over the whole header. Reason: 127.0.0.1 keeps other machines out, not other programs on this machine (an agent's sandbox may reach the port directly and skip the home service's checks); the secret limits the server to the one caller that has it.

`create_app(secret=...)` is required and refuses a secret shorter than 32 characters (`ServeError`). The command reads it from `ANDAMENTUM_SERVE_SECRET` — a credential, so environment and never a flag (a flag shows in `ps` and shell history); it is the one `ANDAMENTUM_*` name `test_interface.py` allows. No secret or a short one is exit 2. The secret is never logged or recorded: `request.json` keeps only `CALLER_HEADERS`.

## Routes (`app.py`)

- `GET /health` (needs the secret like every route) → version, whether a library is open, and the queue state.
- `POST /library/search` `{query, limit, where, since, until}` → hits with `doc_id`, `key`, `title`, `rev`, `start`, `end`, `heading_path`, `text`, `score`. `POST /library/read` `{doc_id, start, end, where}` → the stored markdown, or a span of it. `where` is an optional metadata filter, the same JSON object as `andamentum-docstore search --where`: the search returns only matching documents, and a read of a document that does not match is answered 403. `since` (inclusive) and `until` (exclusive) bound the time a document was first put (`Store.list(since=, until=)`); they are pydantic `AwareDatetime`, so a bare date or a time without a zone is a 422, and `since >= until` is a 422 too. `POST /library/list` `{where, since, until, limit=50 (≤200), cursor}` → `{"documents": [{doc_id, key, title, rev, created_at, updated_at, metadata}], "cursor"}`, newest first; `cursor` is `null` when the page is shorter than `limit`, and a cursor the store did not issue is a 422. All three answer 503 when the server was started without `--store`. `/library/list` calls no model and takes no queue slot.
- `POST /procedure/review_document` `{note, model, reviewer, depth}` (`depth`: `quick`, `standard` (default) or `deep`) → `ReviewResult` as JSON; every edit carries its `id`.
- `POST /procedure/accept_edits` `{note, edits}` → `AcceptedEdits` (`text`, `applied`, `not_applied`). No model.
- `POST /procedure/research` `{question, mode, depth, model}` → the research result. Web modes are refused (422) unless the server was started with `--searxng-url` or `--browser`.

Rules every route keeps:

- **Bodies refuse an unknown field** (`extra="forbid"`), so a misspelt field is a 422, not a silent default.
- **Every error is `{"error": "<one sentence>"}`**, including validation errors and an unknown route (404 "no such route"); the caller passes it on unchanged. A failed run is a 500 naming the procedure and the exception.
- **The model is named in each request**; the server has no default model.
- **No route takes a path, a store or a URL to read.** A note is reviewed through `ReviewedDocument.from_markdown`, never `open_source`, so a note that reads like a path is reviewed as those words. Search hits leave out the document's source location (a local path) on purpose.
- **The confidentiality tripwire runs** as on the command line (`ConfidentialityMarkerError` → 422). There is no bypass field.

## Model queue (`queue.py`)

A local Ollama model (`ollama:NAME` without `-cloud`) serves one request at a time and holds gigabytes while it does, so every call that uses one holds one `asyncio.Lock` for its whole run. A call on any other model takes a slot of a `Semaphore(4)`. `/library/search` holds the local lock on a hybrid store, because the store embeds the query with a local model; on a keyword store (`--index keyword`, `create_app(index="keyword")`, no models) it calls no model and takes no slot. `accept_edits` takes no slot. The rule matches the user's standing rule: never two local model calls at once; cloud calls may overlap, about four at a time.

## Records

Every procedure call writes `out/<UTC time>-<6 hex>/request.json` (procedure, body, and the caller headers `X-Agent`, `X-Run-Session`, `X-Scope` when present) before it runs, then `result.json` or `error.json`. A result therefore outlives a client that stopped waiting. Library calls are not recorded.

## Layering

`serve` depends on `core`, `whetstone`, `deep_research` and `document_store`, all imported inside the functions that use them (`_open_store`, `_research`, `_review`, `_accept`), so starting the server loads no model library. Nothing depends on `serve`; `tests/test_serve.py::test_nothing_imports_serve` enforces it.

## Tests

`tests/test_serve.py` runs the app in process (`httpx.ASGITransport`) with the module-level helpers (`_open_store`, `_research`, `_review`, `_accept`) replaced by stubs: the secret (no, wrong, unprefixed or longer header → 401 on a real, a procedure and an unknown route, with no record), body validation, the error shape, the records, the queue (two local calls run one after the other, two cloud calls overlap), the library routes over a stub store, and the command's exit codes. No test calls a model or a real store.

## Open questions (owner's decision)

- `/library/read` returns the stored markdown only, never the original bytes (a PDF).
- A research call can run longer than the caller's own timeout (30 minutes for the first caller). The caller then reports a 502, but the server finishes the run and writes `result.json` under `--out`.
