# andamentum-compose: a task in, a finished document out

`andamentum-compose` writes a document from a task. You give it what to write (and optionally files or URLs to draw on); it compiles a brief, extracts evidence from the sources, plans an outline, drafts section by section, then reviews and revises the whole document in one loop until a review finds nothing major or moderate. There is no approval step and nothing is sent anywhere: an email is written as a text file.

The result is a plain **document folder** in the folder you name with `-o/--out`: markdown sections you can read and edit, the evidence, a report, and the rendered files (`.docx`, `.md`, `.html`, `.txt`) in `out/`. The tool writes only into that folder.

Working on an existing Word file (checking it, answering reviewers' comments, refreshing numbers, inserting citations) is the separate tool `andamentum-word`; see `docs/word.md`. To write a paper from a project folder (a description, notes and result tables), use `andamentum-paper` (see the guide).

## Install

```bash
uv tool install "andamentum @ git+https://github.com/timolassmann/andamentum.git"
andamentum-compose --help
```

Every command that calls a model takes `--model` (any pydantic-ai model id, for example `anthropic:claude-haiku-4-5` or an Ollama model); there is no hidden default. Three jobs are done by a model: the `drafter` writes the sections, the `critic` reviews and revises the whole document, and the `judge` decides whether a revision is better than the text before. On the command line `--model M` does all three. One model for all three works but weakens the independence of the checks; to give each job its own model, call `write_document` from Python with `Roles(drafter=..., critic=..., judge=...)`. In the revise loop the `critic` model reviews and writes the revision, and the `judge` model compares the two texts.

## Write a document

```bash
andamentum-compose write "A one-page memo on the SaltLog pilot for the steering group" \
  --out memo --genre memo --source notes.md \
  --model anthropic:claude-haiku-4-5
```

`--genre` picks the kind of document: `email`, `memo`, `report`, `article`, `howto`, `proposal` or `grant` (list them with `andamentum-compose genres`, or pass your own `.yaml` file). Without it, the brief compiler chooses. `--source` is repeatable and takes a file (PDF, Word, HTML, markdown, text) or a URL. A source that looks confidential is refused unless you pass `--confirm-own-sources`. The folder named by `--out` must not exist or must be empty.

What you get in `memo/`:

| path | what it is |
|---|---|
| `out/` | the finished document, in the genre's formats (`--format docx --format md ...` to choose) |
| `report.md` | what happened: rounds, the checks, a "For the authors" list (what is still open) and open questions |
| `sections/*.md` | the sections, one markdown file each, with revision and status in the front matter |
| `brief.json`, `outline.json`, `improve.json` | the frozen brief, the outline and what the revise loop did (its rounds, the checks on the final text) |
| `reviews/round-NN/` | each round of the loop: the review, the revision and the gate record |
| `evidence/` | the sources as read, and the facts extracted from them (each with its verbatim quote) |
| `log.jsonl` | every model call: role, model, tokens |
| `bundle.yaml` | the folder's manifest |

The drafter marks each use of a fact as `[[f12]]`; the finished document turns these into numbered citations and a Sources list. Every fact carries a quote that the code found in the source; a fact whose quote is not in the source is dropped. Provenance (which model wrote which sections, which checks ran) is stamped into the output; `--no-provenance` leaves it out, but is refused for genres that require it (`grant`).

Exit 0 when the goal was met, 1 when the run finished but the goal was not (the stop reason and the open questions are in `report.md`; the files are written), 2 usage error, 3 an input could not be read, 4 the run failed.

### The revise loop and when a run stops

After drafting, the sections are joined under their headings into one text and go through the one revise loop of `whetstone` (`revise_document`). Each round: a review of the whole text (the brief, the extracted facts and the source texts are its sources; the compose checks that fail, such as a missing required section, a missing `must_include` item, a heading inside a body or an unknown `[[fN]]` marker, join the review as major findings); if the review finds nothing major or moderate the loop stops; otherwise one call writes the whole document again and a gate decides whether to keep it. The gate keeps a revision only when the length is inside the brief's word range, no count of numbers without a source, intervals without a source line, `[TO FILL]` or `[CITE]` placeholders, unknown fact markers, missing `must_include` items or missing or changed section headings goes up, and a comparison by the `judge` model, in both orders, prefers it. A revision that renames, adds, removes or reorders a section heading is never kept. The kept text is split back into the section files; a section the loop did not change keeps its file exactly as drafted. The text form of the loop turns each blank-line separated block into one paragraph, so a list or a table is written with one item or row per paragraph for the loop and read back as a list or a table.

The run stops at `goal_met` (a review found nothing major or moderate), at `no_progress` (a revision was not kept, or there was nothing to revise), at `cap_reached` (4 revisions per run; `max_rounds=` in Python) or at `unresolvable` (no section got any text). A resumed run does not repeat a finished loop. When the run stops, `report.md` and the summary name the compose checks still failing on the final text. `andamentum-compose check` runs the compose checks and one review of the folder and reports both, and the `goal_met` column of `eval` uses the same rule (no failed error check and no major or moderate finding). The review reads the working text, with its `[[fN]]` markers, not the rendered document.

The section "For the authors" in `report.md` (and the `for the authors:` line the command prints) lists what a person still has to decide: the `[TO FILL]` markers left in the text, the findings the last review still held and the numbers no source gives, and the sources that were read only in part (cut at the size limit, a table with more rows than the 25 kept, or research findings in place of whole papers).

### Evidence from tables

A `.csv` or `.tsv` source becomes one fact per data row, read by code with no model call (a quoted field may hold a comma); the quote is the row itself. A number in the revised text that no source line gives is counted by the gate and may not go up.

### Research

`--research WHERE` runs a literature or web search for the task and lets the document cite what it finds. `--research auto` lets the genre pick where it looks: scholarly databases for `article`, `grant` and `report`; the web for `memo`, `email` and `howto`; both for `proposal`. `--research web`, `--research scholarly` or `--research both` names the place instead. Web search needs `--searxng-url ADDRESS` or `--browser` (an isolated Chrome in a podman container that the run starts and removes). Every finding is a claim with a quote copied word for word from a real passage and checked by code; the findings become sources. The search sends your task text (never text from your sources) to the sources and keeps what it learns in `research.db` in the document folder. Contact addresses and keys come from the environment (`OPENALEX_EMAIL`, `OPENALEX_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, read from `.env`); `--mailto` sets the address.

## Continue, check, render

```bash
andamentum-compose continue memo --model anthropic:claude-haiku-4-5   # pick up where a run stopped
andamentum-compose status memo                                          # where does it stand?
andamentum-compose check memo --model anthropic:claude-haiku-4-5        # the checks once, no revision
andamentum-compose render memo --format docx                            # render the sections again into memo/out/
```

`continue` repeats the run as `write` started it: the task, genre, sources, research, formats, provenance and `--confirm-own-sources` are recorded in the folder (`bundle.yaml`, under `metadata`) and read back, so it takes only the folder and `--model`. It skips finished steps (a finished revise loop is not repeated). `--searxng-url`, `--browser` and `--mailto` are machine-specific and not recorded; give them again only when the folder was started with web research that did not finish. `--confirm-own-sources` on `continue` lets a source that was refused at `write` through. A folder that holds no recorded settings (made by `new`, or by an older version) cannot be continued: exit 3. `check` prints each check as pass or FAIL, then the findings of one review, and exits 1 when the goal is not met. `render` needs no model call; it names the model in the provenance from the folder (or `--model`). `render --plain --format docx -o notes.docx` renders the bare text, with no citations, Sources list or provenance, to one file.

## Read and edit a folder without a model

These commands call no model; an agent or a person can use them to work on the sections directly.

```bash
andamentum-compose new --out paper --title "SaltLog pilot" --scaffold article   # an empty folder with the article sections
andamentum-compose sections paper                    # id, revision, status, words, title
andamentum-compose show paper s01                    # one section in full
andamentum-compose edit paper s01 --from body.md --revision 1   # replace a body (or --from - for stdin)
andamentum-compose add paper --title "Limitations" --after s03
andamentum-compose validate paper                    # structural checks; exit 1 on an error
```

`edit` names the revision you read and is refused if the section has moved on, so two editors cannot overwrite each other.

## Compare with a single model call

```bash
andamentum-compose eval --genre memo --out eval-out --model anthropic:claude-haiku-4-5
```

Runs the synthetic tasks that ship with the package, once through compose and once as one model call, checks both with the same checks and has a judge compare them. Writes `eval.json` and `eval.md` into the folder. It calls a model many times; use a cheap one.

## Python

```python
import asyncio
from andamentum.compose import Roles, write_document

result = asyncio.run(
    write_document("A one-page memo on the SaltLog pilot", out="memo", roles=Roles.all("anthropic:claude-haiku-4-5"))
)
print(result.goal_met, result.outputs)
```

`write_document(task, *, out, roles, ...)` and `continue_document(folder, *, roles, ...)` are async and return a `ComposeResult` (`folder`, `outputs`, `goal_met`, `stop_reason`, `rounds`, `open_questions`, `for_authors`, `usage`; `failing_checks` is a property). The errors derive from `ComposeError`; a bad argument raises `ComposeUsageError`.

## What leaves the machine

- **Model calls**: the text of your task, the sources and the sections goes to the models you name. Use a local (Ollama) model to keep it on the machine.
- **URL sources** you pass are fetched; private and internal addresses are refused.
- **Research** (`--research` only): your task text goes to the search engine you name and to OpenAlex, Europe PMC and arXiv. Run it on a task you are willing to publish.
- Nothing is ever sent by the tool: no mail, no upload.

## Limits

- The review and the judge are only as independent as the models behind them; when it matters, give the drafter, the critic and the judge different models through `Roles` in Python. The loop uses the `critic` model for the review and for writing the revision.
- A citation in the finished document says the fact has a verbatim quote in the source. It does not say the source is right.
- The review and the judge do not report their tokens, so the usage figures in the report are a lower bound for the `critic` and `judge` roles; the revision's tokens are counted under the drafter.
- The `grant` genre is generic: funder specifics enter only through the call text you pass as a source.
