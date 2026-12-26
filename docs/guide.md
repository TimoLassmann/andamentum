# Using andamentum

This guide shows what each andamentum tool does and how to start it, with commands you can copy. Every command's `--help` ends with the same examples, and a test checks that each of them is accepted by the command.

## Install

```bash
uv tool install "andamentum @ git+https://github.com/timolassmann/andamentum.git"
andamentum list
```

`andamentum list` prints every tool, what it does and whether it needs a language model. The optional extras (`pdf`, `html-articles`, `vlm`) are explained in the [README](../README.md#installation).

## Find the tool for your job

| I want to ... | Command |
|---|---|
| turn a PDF, Word file, slide deck or web page into markdown | [`andamentum-harvest`](#harvest-any-file-to-markdown) |
| split markdown into pieces for a search index | [`andamentum-chunker`](#chunker-split-markdown) |
| keep a collection of documents and search it | [`andamentum-docstore`](#docstore-store-and-search-documents) |
| research a question on the web and in the literature | [`andamentum-research`](#research-research-a-question) |
| check a claim or answer a question by weighing evidence | [`andamentum-epistemic`](#epistemic-weigh-evidence-for-a-claim) |
| check the citations and reference list of my draft | [`andamentum-references`](#references-check-citations) |
| get a review of my own draft, with tracked changes | [`andamentum-whetstone`](#whetstone-review-your-own-draft) |
| revise my draft until a condition holds | [`andamentum-whetstone revise`](#revise-until-a-condition-holds) |
| check readability and style, without a model | [`andamentum-proofread`](#proofread-readability-and-style) |
| write a new document (email, memo, report, article, proposal, grant) from a task | [`andamentum-compose`](#compose-write-a-new-document) |
| work on a Word file I already have: check it, answer reviewers, refresh numbers, add citations | [`andamentum-word`](#word-work-on-an-existing-word-file) |
| write a paper from my claims, sources and result tables | [`andamentum-paper`](#paper-write-a-paper-from-a-project-folder) |
| check a new model before a long run | [`andamentum-model-check`](#model-check-check-a-model-before-a-long-run) |
| score a text, or compare two texts, against criteria | [`andamentum-llm-judge`](#llm-judge-score-or-compare-texts) |
| draw a chart from a table | [`andamentum-figures`](#figures-charts-from-a-table) |
| check a chart image for layout problems | [`andamentum-vision-critique`](#vision-critique-check-a-chart-image) |
| turn markdown into a styled HTML page or PDF | [`andamentum-typeset`](#typeset-markdown-to-html-or-pdf) |
| let another program on this machine search my library, review a note or run research | [`andamentum-serve`](#serve-a-local-http-server) |
| build or check an agentic system in the house style | [`andamentum-agentic-dialect`](#agentic-dialect-the-house-style) and [`andamentum-forge`](#forge-a-small-package-from-a-brief) |

`andamentum <tool> ...` is the same as `andamentum-<tool> ...`.

## What every tool has in common

- **Input** is the first argument: a file, a web address, a text or a question. Where the input is text, `-` reads it from stdin.
- **Output.** A tool with one result prints it, and `-o FILE` writes it to a file instead. A tool that makes several files writes all of them into the folder you name with `-o DIR`. No tool writes anywhere else, not into the current folder and not into your home folder.
- **`--json`** prints the result as JSON, for scripts and agents.
- **Models.** A tool that calls a language model needs `--model MODEL`. There is no default model and no environment variable for it. Any [pydantic-ai](https://ai.pydantic.dev/models/) model id works, for example `anthropic:claude-haiku-4-5` or a local Ollama model such as `ollama:inkling-2-mini`. A second model has a name that says its job: `--embedding-model`, `--reranker-model`, `--decision-model`, `--figure-model`, `--page-model`.
- **API keys** come from the environment, as each provider documents (for example `ANTHROPIC_API_KEY`). They are never flags.
- **`--offline`** means the same in every tool that has it: make no network call besides the model.
- **Presets, not knobs.** The command line gives a few named presets (`--depth quick|standard|deep`, `--reviewer methods`, `--genre memo`, `--journal nature`). Every finer setting is a keyword argument of the tool's Python function.
- **Exit codes** are the same in every tool:

  | Code | Meaning |
  |---|---|
  | 0 | success |
  | 1 | the tool ran and the result is negative: problems found, a condition not met, a check failed; the output is still written |
  | 2 | usage error: a wrong or missing argument |
  | 3 | the input could not be read: missing file, unreachable address, unsupported format |
  | 4 | the run failed: a model or network error, or a crash |

- **Errors** go to stderr as one line that starts with `error:` and says what to do.

The full rules are in [interface.md](./interface.md).

## Sources and search

### harvest: any file to markdown

Reads PDF, HTML, Word, PowerPoint, markdown and plain text, and finds the kind itself. No model in the default `fast` mode. `--mode accurate` (PDF only) also describes the figures with a vision model. Text that is in the PDF is copied as it is; a scan is read page by page by a second vision model, which needs the `vlm` extra.

```bash
andamentum-harvest paper.pdf -o paper.md
andamentum-harvest https://example.org/article -o article.md
andamentum-harvest paper.pdf --mode accurate --figure-model ollama:inkling-2-mini -o paper.md
```

Python: `andamentum.harvest.extract(source)`.

### chunker: split markdown

Splits markdown at headings, then paragraphs, then sentences. Code blocks, tables and front matter are never cut. No model.

```bash
andamentum-chunker notes.md --max-chars 2000 -o chunks.json
andamentum-chunker notes.md --max-chars 2000 --text-only
```

Python: `andamentum.chunker.chunk(text, max_chars=2000)`.

### docstore: store and search documents

One SQLite file holds your documents, every revision of them and the original bytes. `ingest` and `list` need no model. `sync` builds the search index with an embedding model, and you can stop it with Ctrl-C and start it again to continue. `search` needs the embedding model and a reranker.

```bash
andamentum-docstore ingest store.db paper.pdf notes.md
andamentum-docstore sync store.db --embedding-model embeddinggemma-2:latest
andamentum-docstore search store.db "what limits the method?" \
    --embedding-model embeddinggemma-2:latest --reranker-model BAAI/bge-reranker-v2-m3
andamentum-docstore update store.db notes --set public=true
andamentum-docstore list store.db --where '{"type": "note"}' --since 2026-11-19T00:00:00+08:00
andamentum-docstore delete store.db notes --purge
andamentum-docstore sync store.db --index keyword
andamentum-docstore search store.db "salt records" --index keyword
```

`--index keyword` on `sync` and `search` searches by words only and calls no model at all: no embedding model, no reranker, no Ollama. The hits come back in keyword-score order (BM25), so a passage with more of your words usually ranks higher, and a passage that says the same thing in other words is not found. The default, `--index hybrid`, also matches by meaning and reranks the hits, and needs both models. The two indexes are separate, so sync the store with the same `--index` that you search with; one store file can hold both.

`list` and `search` take `--since TIME` and `--until TIME`: only the documents first stored in that window (`--since` included, `--until` not). An update does not make a document new again. Give each time in ISO 8601 with its zone, such as `2026-11-19T00:00:00+08:00` for midnight in Perth or `2026-11-18T16:00:00Z` for the same moment in UTC; a bare date or a time without a zone is refused, because midnight UTC is not midnight where you are. `delete` hides a document, and Python's `Store.restore` can bring it back; `delete --purge` removes it, every revision and its original bytes for good, and also takes the id of a document deleted earlier.

Also: `get`, `list`, `delete`, `update` (set one metadata key of a document, keeping the others) and `enrich` (add identifiers, facts, bibliographic data, extracted fields or labels). Design and measurements: [document_store/overview.md](./document_store/overview.md). Python: `andamentum.document_store.Store`.

### research: research a question

Plans the question, searches, reads, takes notes and writes a report. Every finding in the report is a quote that the code found in the page. `--mode` chooses where to search: `scholarly` (OpenAlex, Europe PMC, arXiv), `web` or `both`. Web search goes through an isolated Chrome in an Apple container, which the run starts and removes. `--cdp-url URL` uses a Chrome that is already running instead (for example inside the same container as the run, where a second one cannot be started, or on a machine that is not a Mac with Apple silicon). `--depth quick|standard|deep` sets how much it reads; `standard` is the default.

A search asks DuckDuckGo first, and Bing when DuckDuckGo gives no usable answer.

```bash
andamentum-research "How much carbon do salt marshes store?" --mode scholarly --model anthropic:claude-haiku-4-5
andamentum-research "How much carbon do salt marshes store?" --mode both --model anthropic:claude-haiku-4-5 \
    --depth deep -o marsh
andamentum-research "How much carbon do salt marshes store?" --mode both --cdp-url http://127.0.0.1:9222 \
    --model anthropic:claude-haiku-4-5 --page-model ollama:molmoweb2
```

Some pages show their answer only after a click, a form or a filter. `--page-model` names a local MolmoWeb 2 model (Ollama, about 16 GB of memory) that operates such a page when a question is still open. The report still cites only text that a page showed.

Without `-o` the report goes to stdout. With `-o DIR` the folder gets the report and a log. `--store PATH` keeps what the run found for later runs. Design: [deep_research/overview.md](./deep_research/overview.md). Python: `andamentum.deep_research.research(question, mode=..., model=...)`.

### epistemic: weigh evidence for a claim

`ask` answers a question and `verify` checks one claim. Both collect evidence for and against, and keep the database and report in `-o DIR`. Web evidence needs `--browser`.

```bash
andamentum-epistemic verify "Restored salt marshes store more carbon than bare mudflats." \
    --model anthropic:claude-haiku-4-5 --embedding-model embeddinggemma-2:latest \
    --browser --json
andamentum-epistemic ask "Does salt marsh restoration increase carbon storage?" \
    --model anthropic:claude-haiku-4-5 --embedding-model embeddinggemma-2:latest --browser -o marsh
andamentum-epistemic inspect marsh
```

Details: [epistemic/overview.md](./epistemic/overview.md).

## Your own drafts

### references: check citations

Checks the citations of a draft against its reference list, in any citation style, then looks up each entry in Crossref: does the work exist, and do the title, year and first author match? Only the reference entries go to Crossref, never the draft. A model is used only for cases the text leaves open. Exit 1 when it finds problems.

```bash
andamentum-references draft.md
andamentum-references draft.md --offline --json -o report.json
andamentum-references draft.docx --model anthropic:claude-haiku-4-5
```

Python: `andamentum.references.check_references(text)`.

### whetstone: review your own draft

Reviews a draft that you wrote. The default run reviews, writes the suggested edits as tracked changes, checks the references (with `--check-novelty` it also lists what the draft claims as new and checks those claims against the literature). The format of each `-o` file comes from its extension: `.md`, `.html` or `.docx`, and you can give `-o` more than once. whetstone refuses material that someone shared with you in confidence, such as a manuscript you review for a journal.

```bash
andamentum-whetstone review draft.docx --model anthropic:claude-haiku-4-5 \
    -o draft.reviewed.docx
andamentum-whetstone review draft.docx --model anthropic:claude-haiku-4-5 \
    --no-editor --offline -o review.md -o draft.reviewed.docx
andamentum-whetstone review draft.md --model anthropic:claude-haiku-4-5 \
    --reviewer methods --brief @guidelines.md -o review.md
andamentum-whetstone review draft.md --model anthropic:claude-haiku-4-5 \
    --source results.csv --depth deep -o review.md
```

- `--reviewer` picks a named reviewer: `default`, `claims`, `methods`, `framing`, `reader`, `adversary` or `editor`. `andamentum-whetstone reviewers` lists them. A comma-separated list runs them one after another.
- `--brief TEXT` (or `@FILE`) says what to review against, for example a journal's guidelines.
- `--no-editor` gives comments only, `--no-references` skips the reference check, and `--offline` keeps the reference check but skips the Crossref lookup.
- `--depth quick|standard|deep` sets how hard the review looks (default `standard`). `quick` is one call for all criteria; `standard` is one call per criterion, each reading the whole draft; `deep` adds gap rounds and one call per finding that checks it against the text.
- `--thinking none|low|medium|high` asks the model for a thinking level in every call (with `revise`: the review, the rewrite and the judge). Without the flag the model uses its own default. Only Ollama and OpenAI models read it. A local model is several times faster with `--thinking none`: one paper through `revise` took 68 minutes with it and did not complete in 100 minutes without it (one measurement, one 20 GB model, a 64 GB laptop).
- `--source FILE_OR_URL` (repeatable) names a file the draft was written from, for example a results table. Every call reads all sources, and a finding may quote one: it is listed in the report with the source's name, and in the `.docx` it is in the report body, not a comment. An unreadable source exits 3; a web address is refused with `--offline`.
- `--decision-model NAME` lets a local decision model answer the document-type question instead of `--model`.
- Other commands: `checklist` (a fixed set of checks, one call per check, and a coverage table that you can compare between versions; `--source` works as on `review`, and there is no `--depth`), `panel` (several simulated experts), `verify-provenance` (no model).

Full guide: [whetstone.html](./whetstone.html).

### revise: until a condition holds

`revise` reviews the draft, rewrites the whole document in one call and reviews it again, until a condition holds, for at most 4 revisions. Give the condition in your own words with `--until` (it becomes one more criterion of every review), or choose a fixed check with `--until-clean structure|citations|figures`. `--depth` and `--source` work as on `review`: the reviewer, the rewrite and the judge all read the sources. The condition counts as met the first time it holds.

A rewrite replaces the text only when it passes a gate. Code checks come first: the rewrite may not add a number no source gives, an interval no source line holds, or a `[TO FILL]` or `[CITE]` marker, and its length must stay within 50% of the text before. Only then does a judge read both texts, in both orders, with the sources, and the rewrite is kept only if the judge prefers it (a tie is not kept). The run stops when a rewrite is not kept; the output is the last text that was kept. Exit 1 when the run stops before the condition holds.

```bash
andamentum-whetstone revise draft.docx --model anthropic:claude-haiku-4-5 \
    --until "the introduction motivates the study" -o draft.revised.docx
andamentum-whetstone revise draft.md --model anthropic:claude-haiku-4-5 \
    --until-clean structure --source results.csv -o draft.revised.md -o draft.revised.docx
```

`-o FILE.md` is the revised text, `.html` the same typeset, and `.docx` the input with every change as a tracked change. A Word file cannot carry a new heading, a table that changes shape or a changed heading level; the rewrite is told not to make them (also when the input is markdown but a `.docx` is among the outputs), and whatever it made anyway is printed as "not done", never dropped. Numbers and intervals the code checks still find in the final text are printed as "left for you".

`--until-clean structure` makes up to 4 rounds of review, rewrite and gate and stops early when the review finds no major or moderate problem; reaching the 4 rounds is a normal end (`rounds_done`, exit 0), and the findings still open are listed for you; pair it with `--reviewer reader` for the flow of the text. `--until-clean citations` holds when every citation matches the reference list. `andamentum-whetstone revise --help` also shows the figure check.

### proofread: readability and style

Readability scores (SMOG, Flesch-Kincaid) and style checks (weasel words, passive voice, duplicate words, weak openers, adverbs). No model, and the same text always gives the same result.

```bash
andamentum-proofread draft.md
andamentum-proofread draft.md --json -o report.json
andamentum-proofread talk.pptx --slides --allow MEK,RAS
```

Python: `andamentum.proofread.analyze(text)`.

## Writing

### compose: write a new document

Give a task and get a finished document. compose writes a brief, collects the evidence from your sources, plans an outline, drafts each section, then reviews and revises the whole document until a review finds nothing major or moderate. There is no approval step and nothing is sent anywhere: an email is written as a text file. The result is a folder of markdown sections plus `.docx`, `.md`, `.html` and `.txt` files.

```bash
andamentum-compose write "A memo on the SaltLog pilot" -o memo --model anthropic:claude-haiku-4-5
andamentum-compose write "A grant application for the Apollo study" -o grant --genre grant --research scholarly --model anthropic:claude-haiku-4-5
andamentum-compose genres
```

`--genre` is the preset: `email`, `memo`, `report`, `article`, `howto`, `proposal` or `grant`. `--research auto|web|scholarly|both` adds a research run. Full guide: [compose.md](./compose.md).

### word: work on an existing Word file

Every command writes a copy into `-o DIR`. Your file is never changed. `check` looks at citations, retractions, web addresses, cross-references, statistics and numbers. `respond` answers comments and reviewer reports. `bind-numbers` and `refresh` keep the numbers in the text the same as your result files. `draft` writes new text into the file as tracked changes, reviews and revises it in the one revise loop (at most 2 revisions, each kept only when its gate passes), then cites it: each uncited background sentence gets a paper that was read and supports it, and the papers read are kept in a document store (`--store PATH`).

```bash
andamentum-word check draft.docx -o checked
andamentum-word respond draft.docx --reviews reviews.txt -o answered --model anthropic:claude-haiku-4-5
andamentum-word draft "A methods paragraph on the SaltLog assay" --into draft.docx -o drafted --model anthropic:claude-haiku-4-5
```

`andamentum-word mcp` gives the same commands to Claude Code and Claude for Word. Full guide: [word.md](./word.md).

### paper: write a paper from a project folder

Describe the work in `apollo-study/brief.md` (the question, what you expect, the audience and the length), put your notes in `apollo-study/sources/` and your result tables in `apollo-study/results/`; both folders are optional. `andamentum-paper` gives everything to one model, which drafts the whole paper and finds the findings in the tables itself. Then the one revise loop of `andamentum-whetstone` takes over: each round it reviews the paper against your inputs, rewrites the whole paper, and keeps the rewrite only when the code checks pass (no more numbers that are not in your inputs, no more placeholders, a length within bounds) and a judge prefers it in both orders. The run stops when a review finds nothing major or moderate, when a rewrite is not kept, or after 4 rounds. `--depth {quick,standard,deep}` sets how thoroughly each round reviews (default `standard`). The folder keeps `draft.md`, `rounds/round-NN/` (review, rewrite, gate record), `paper.md` (the final version) and `result.json` (rounds and gate records). Nothing is searched or sent: references the paper needs are marked `[CITE: ...]` and missing information `[TO FILL: ...]`.

```bash
andamentum-paper apollo-study -o apollo-paper --model ollama:gemma4:31b-cloud
andamentum-paper apollo-study -o apollo-paper --model ollama:gemma4:31b-cloud --depth quick --json
```

`--thinking none|low|medium|high` works as for `andamentum-whetstone`: it applies to the draft and to every call of the loop.

To work on a Word file you already have, use `andamentum-word draft`.

### model-check: check a model before a long run

Sends one small job with a known answer to the model, the way every andamentum command sends its calls: once at the model's default thinking and once with thinking off. It prints the seconds, the number of requests, the output tokens, the length of the thinking text and whether the answer was right, and lists each problem (more than one request for one answer, a wrong answer, thinking text with thinking off). It takes about a minute. Run it before you start a long run on a model you have not used before.

```bash
andamentum-model-check --model ollama:gemma4:26b
andamentum-model-check --model ollama:gpt-oss:20b --json -o check.json
```

### llm-judge: score or compare texts

Scores one text against criteria (your own in a JSON file, or six built-in ones), or compares two texts in both orders. One `--model` is one judge; give `--model` more than once for a panel that must agree. Every result says how confident it is and whether a person should look.

```bash
andamentum-llm-judge score "SaltLog records salinity every ten minutes." --model anthropic:claude-haiku-4-5
andamentum-llm-judge compare "Paris is the capital of France." \
    "The capital of France is Lyon." --context "What is the capital of France?" --model anthropic:claude-haiku-4-5
```

More: [llm_judge.html](./llm_judge.html).

## Figures and pages

### figures: charts from a table

Draws a chart from a CSV or JSON table. No model. `--kind` is the chart type (`bar`, `line`, `scatter`, `box`, `violin`, `histogram`, `heatmap`, `strip`, `swarm`, `stacked`; `auto` by default). `--journal` sets size and font for `nature`, `science`, `cell`, `plos`, `showcase` (slides) or `report`. The format follows the `-o` extension.

```bash
andamentum-figures results.csv --kind bar --x group --y value -o figure.svg
andamentum-figures results.csv --x group --y value --journal showcase -o slide.png
andamentum-figures plot results.csv --x group --y value --journal report --style andamentum --svg-inline -o figure.svg
```

`andamentum-figures palettes` and `andamentum-figures journals` list the presets.

### vision-critique: check a chart image

A vision model looks at a rendered figure and reports overlapping labels, legibility, legend placement and aspect ratio, with fixes from a fixed list. Validated local model: `ollama:qwen3.8`.

```bash
andamentum-vision-critique figure.png --model ollama:qwen3.8
andamentum-vision-critique figure.png --model ollama:qwen3.8 \
    --context "a two-column journal figure" -o critique.json
```

### typeset: markdown to HTML or PDF

Renders markdown in one of three styles: `article`, `cv` or `report`. The format follows the `-o` extension. PDF needs the `pdf` extra.

```bash
andamentum-typeset notes.md -o notes.html
andamentum-typeset notes.md --style report -o notes.pdf
```

## Building agentic systems

### agentic-dialect: the house style

The house style for systems built on pydantic-graph and pydantic-ai: nine laws, a short brief for each kind of step, a checklist, a skeleton to copy, and `check`, which tests code against the laws (exit 1 when it finds a violation).

```bash
andamentum-agentic-dialect check src/mypipeline
andamentum-agentic-dialect role worker
andamentum-agentic-dialect law L7
```

### forge: a small package from a brief

Turns a plain-language brief into a small, runnable function package in the house style and tests it in a sandbox (podman by default). It refuses apps, agents and services.

```bash
andamentum-forge build "Count the words in a text and return the ten most common." \
    --model anthropic:claude-haiku-4-5 -o wordcount
andamentum-forge design "Count the words in a text and return the ten most common." \
    --model anthropic:claude-haiku-4-5 --json
```

Design: [forge-architecture.html](./forge-architecture.html).

## Serving other programs

### serve: a local HTTP server

`andamentum-serve` answers HTTP requests on 127.0.0.1 only, for a program that does not use Python. It needs the `serve` extra (`pip install 'andamentum[serve]'`). Each request is one `POST` with a JSON body, and the answer comes when the work is done; an error answer is `{"error": "..."}`. The routes:

- `/library/search` (`{"query", "limit", "where", "since", "until"}`), `/library/list` (`{"where", "since", "until", "limit", "cursor"}`) and `/library/read` (`{"doc_id", "start", "end", "where"}`) search, list and read the document store given with `--store` (never write to it). Without `--store` they answer 503. `since` and `until` keep to the documents first stored in that window, as `andamentum-docstore list --since` does: ISO 8601 times with their zone (`"2026-11-19T00:00:00+08:00"`); a bare date or a time without a zone is a 422. `/library/list` returns `{"documents": [...], "cursor": ...}`, newest first, each with `doc_id`, `key`, `title`, `rev`, `created_at`, `updated_at` and `metadata`; `limit` is 50 unless given (at most 200), and `cursor` is `null` on the last page, otherwise the value to send for the next one. `where` is optional: a metadata filter in the same form as `andamentum-docstore search --where`. The search then returns only matching documents, and a read of a document that does not match is answered 403. For example, `{"where": {"public": true}}` gives only documents whose metadata holds `"public": true`; set that key with `andamentum-docstore update store.db DOC --set public=true`.
- `/procedure/review_document` reviews a markdown note sent as text (`{"note", "model"}`); each suggested edit has an `id`.
- `/procedure/accept_edits` applies the edits you accepted to the note (`{"note", "edits"}`) and says which ones it could not apply. No model.
- `/procedure/research` researches a question (`{"question", "mode", "depth", "model"}`); web research goes through an isolated Chrome that each call starts and removes.

Each procedure request names its model. Requests on a local Ollama model run one at a time; cloud models run side by side, at most four. Every procedure call is written to the `--out` folder (`request.json`, then `result.json` or `error.json`).

The server needs a shared secret: set `ANDAMENTUM_SERVE_SECRET` (at least 32 characters) in its environment, and give the same value to the one program that calls it. Every request, `/health` included, must send `Authorization: Bearer <secret>`; any other request gets 401 and nothing runs. 127.0.0.1 keeps other machines out, but not other programs on this one, so the secret is what limits the server to its caller. It is never a flag, because a flag shows in `ps` and in shell history.

```bash
export ANDAMENTUM_SERVE_SECRET="$(openssl rand -hex 32)"
andamentum-serve --out records/
andamentum-serve --out records/ --store library.db \
    --embedding-model embeddinggemma-2:latest --reranker-model BAAI/bge-reranker-v2-m3
andamentum-serve --out records/ --store library.db --index keyword
```

With `--index keyword` the server opens the store with the keyword search and needs no model: `/library/search` finds passages by their words, in keyword-score order. Sync the store with `andamentum-docstore sync library.db --index keyword` first; the server syncs new documents itself on each search, without a model.

## From Python

Each tool has one main Python function, which `andamentum list` names. The first argument is the input, everything else is a keyword argument, and a function that calls a model needs `model=`. Python has every setting; the command line has the presets.

```python
import asyncio
from andamentum.whetstone import review_document

result = asyncio.run(
    review_document("draft.md", model="anthropic:claude-haiku-4-5", confirm_own_draft=True)
)
print(result.summary)
```
