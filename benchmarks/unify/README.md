# benchmarks/unify

The development measure for the one reviewer and the one write loop. One file,
`bench.py`; its tests use invented documents only.

```bash
uv run pytest benchmarks/unify          # the default `uv run pytest` does not collect this folder
uv run ruff check benchmarks/unify
```

## Commands

Run from the repository root. Results go to `benchmarks/unify/results/<run>/`
(ignored by git); data goes to `--data DIR` (default `data/benchmarks`, ignored).

```bash
B="uv run python benchmarks/unify/bench.py"
R=benchmarks/unify/results

# once: the three data sets, each with a PROVENANCE.md
$B fetch
$B fetch --set paperwritingbench --convert smoke   # reference PDFs to markdown (docling: slow, large)

# reviewer measure
$B plant --tier smoke --seed 1 -o $R/planted-smoke           # no model
$B review --planted $R/planted-smoke --arm new-standard --model bedrock:MODEL -o $R/review-smoke
$B score $R/review-smoke                                     # prints the table, writes score.json

# writer measure
$B write --tier smoke --system single --model bedrock:MODEL -o $R/write-smoke
$B judge $R/write-smoke --judge-model bedrock:JUDGE          # code checks, form score, pairwise
$B selfcheck --tier smoke --model bedrock:MODEL --judge-model bedrock:JUDGE -o $R/selfcheck-smoke

# the tables of finished runs
$B report $R/planted-smoke $R/review-smoke $R/write-smoke
```

- `--tier smoke|dev|holdout`, `--limit N` for the first N documents. `--model` and
  `--judge-model` are required and have no default.
- Exit codes: 0, 2 usage (an arm or system that is not registered is one), 3 data or
  run folder missing or a file that differs from the manifest, 4 a call or download
  failed.
- A run can be stopped and started again: a finished (document, arm), (project,
  system) or judge call is kept and skipped. Every agent run is one line of
  `log.jsonl` (step, model, seconds, requests, tokens).
- Two documents run at the same time; four judge calls.

## Arms and systems

Two registries in `bench.py`. Add one with the decorator; nothing else changes.

| Name | What |
|---|---|
| system `single` | one plain call with the paper writer's instructions over the idea, the experimental log and the figure captions |

The arms `new-quick`, `new-standard` and `new-deep` call `andamentum.whetstone.review.review_text` at that depth with the document's sources.

The arm `old` (the criterion-cascade reviewer, `run_review`, with the editor off) is removed from the registry together with that reviewer. Its numbers in the result files were measured at commit 2d557fd; to run the arm again, check out that commit (the arm is in `bench.py` there). The result files of the old arm stay readable by `score` and `report`. The system `loop` is registered
when the code it calls exists. Round-against-round comparison and the loop bar come
with `loop`.

## Documents

`manifest.json` fixes the documents of each tier by id and sha256, and the pinned
revision of each data set.

| | smoke | dev | hold-out |
|---|---|---|---|
| review | 2 AI Scientist papers, 1 PaperAudit paper | 10 + 10 | the same 10 AI Scientist papers (plant with another seed), 10 other PaperAudit papers |
| write | 3 PaperWritingBench projects | 12 | 12 |

The write projects have at least four tables and alternate between the two venues.
There are only ten AI Scientist example papers, so dev and hold-out share them and
differ by `--seed`; nothing stops a span planted in dev from being planted again in
hold-out.

## Planting

By code, seeded by `--seed` and the document id.

- AI Scientist papers (the parsed text, bare section lines marked as headings; sources:
  `notes.txt` and every `run_*/final_info.json`): five errors per paper, the kinds in
  rotation: `wrong_number`, `broken_interval`, `wrong_run`, `scale_slip` (these four
  need the sources), `abstract_body`, `direction_flip`, `wrong_label`, `placeholder`.
  A kind the paper has no place for falls back to the next one; the note of the plant
  says so. None of the ten papers has an interval of the form `X (L-U)`, so
  `broken_interval` always falls back to `wrong_number`.
- PaperAudit papers (no sources): five of the set's own edits, spread over its
  corruption types. An edit whose text does not occur exactly once is skipped and counted.
- An edit is accepted only when its place can be named by a string that occurs exactly
  once (the span, widened by up to 80 characters each side). `plant` prints how many
  number candidates passed that rule.
- Each plant records which code checks it raises when applied alone
  (`numbers`, `intervals`, `placeholders`). `wrong_run` uses a real value of another
  run, so it raises none: only a reviewer can find it.

The three checks in `bench.py` are stand-ins: `numbers` is `andamentum.paper.numbers`,
the other two are a few lines each. They are to be replaced by the checks of the
write gate when those exist.

## Scores

Reviewer (`score`):
- **found**: a quote of the finding, at most 400 characters, overlaps the planted span.
  Quotes are located in the planted text with `core.text_match.find_span`.
- **near only**: the finding's text holds the planted string and a short quote is in
  the same sentence. Reported apart, never part of recall.
- recall is split by kind, by set, and by "with sources" / "document only"; every
  figure comes with its count of plants.
- **precision**: the share of findings that match a plant. **Other findings** match
  none. Papers have real flaws, so neither is a false-positive rate.
- quotes not located, quotes over 400 characters, findings with no located quote.
  How many findings the old reviewer dropped itself was not recorded by it.
- requests, input and output tokens, seconds, per review and in total. Tokens are
  summed from the usage of every `pydantic_ai.Agent.run` (the harness wraps it); a run
  that raised is not counted.

Writer (`judge`): per draft and per reference the three check counts, words and the
ratio to the reference, how many of five standard sections are present, and how many
tables of the log have a number in the draft; the form score (five `Field: value`
lines, three calls, the mean; a missing field fails the run); pairwise comparison
against the reference and between systems, both orders, with three fixed criteria.
Identical texts are not sent to the judge.

`selfcheck` writes `single` drafts and tests the measure: the reference beats the
draft and scores higher (needs `fetch --convert`), a copy with ten changed numbers
loses in at least 80% of projects, a copy without its longest section loses in most,
the number check rises on the damaged copy, and a repeated comparison agrees.

## Limits

- All documents are machine learning papers.
- PaperAudit's errors were written by a model and not checked by a person.
- The inputs of PaperWritingBench were derived from the finished papers; a writer may
  recall them. Form scores are not calibrated to human decisions.
- The AI Scientist set is for local evaluation only. No text of a downloaded document
  goes into a committed file, a test or a commit message.
