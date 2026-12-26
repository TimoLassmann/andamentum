# Responsible use of andamentum

`andamentum` is research infrastructure for building agentic reasoning
pipelines in scientific work. Several sub-modules call LLMs, fetch
external content, or produce artifacts that look like submission-ready
scientific output. The tool does not enforce research-integrity rules;
the user does.

This document records the project's expectations of how the package
should and should not be used. The MIT license disclaims warranty —
see [`LICENSE`](./LICENSE). Reading this document and complying with
the guidelines below is your responsibility.

## Intended use

- Drafting and reviewing **your own** scientific writing.
- Rendering scientific figures from **your own** data.
- Building **personal** knowledge bases of materials you have rights to
  access.
- Searching and synthesising literature you have permission to read.
- Reproducible epistemic analysis where each step's provenance matters.

## Out-of-scope uses

The following uses are not supported. Some are technically possible
with the code — possibility is not endorsement.

- **Peer review of confidentially-shared manuscripts.** Whetstone is
  not a peer-review tool, in any of its modes — `review`, `panel` and
  `checklist` are all for drafts you wrote yourself. Do not run any of
  them on documents you received as a journal reviewer, grant-panel
  member, examiner, editor, or under any other confidentiality
  agreement. Most publishers and funders
  currently prohibit sharing such documents with AI tools, including
  cloud LLMs. See [`src/andamentum/whetstone/RESPONSIBLE_USE.md`](./src/andamentum/whetstone/RESPONSIBLE_USE.md).
- **Peer review of grant applications, fellowships, or research
  proposals.** Same reasoning — and the prohibition is now explicit
  in funder policy: NIH NOT-OD-25-122 (AI in peer review), NHMRC AI
  guidance, ARC AI policy, and UKRI's generative-AI guidance all
  prohibit submitting application content to cloud LLMs during
  review. The confidentiality tripwire catches the act of writing
  "Assessor report", "Funding-panel review", or "Peer review of
  grant/proposal", but does NOT catch scheme prefixes (NHMRC APP,
  ARC DP, NIH RFA-) or role labels — those appear in your own draft
  too. The prohibition is your responsibility regardless of what
  the gate detects.
- **Clinical decision support, diagnostic, or therapeutic
  recommendation.** `andamentum-epistemic` is research-stage software;
  its verdicts reflect what a single LLM-driven pipeline concluded
  from the evidence it retrieved within its cycle budget. They are
  not statements of clinical truth.
- **Content used as primary evidence in regulatory or legal
  submissions.** Same reasoning.
- **Mass extraction of paywalled scholarly content** without a
  text-and-data-mining (TDM) licence. Harvest will not check
  publisher Terms of Service for you. The major academic publishers
  (Elsevier, Springer Nature, Wiley, IEEE, ACM and others) contract
  TDM separately and prohibit unlicensed automated access.
- **Multi-tenant content-redistribution services** built on top of
  `document_store` containing third-party copyrighted material.
- **Any workflow where un-disclosed AI assistance violates a
  contractual or legal obligation** — funder rules, journal policies,
  institutional codes, NDAs, MTAs, DUAs.

## AI-use disclosure

Manuscripts, grant proposals, theses, peer reviews, and similar
artifacts that incorporate output from andamentum's LLM-using
tools must disclose that use under the rules of your journal, funder,
and institution. These tools send your text to a model:

- **They write or rewrite text:** `compose`, `word` (`draft`,
  `respond`, `bind-numbers`), and `whetstone` (the editor, `revise`).
- **They judge or extract:** `epistemic`, `deep_research`,
  `references` (only with `--model` or `--decision-model`),
  `llm_judge`, `vision_critique`, `harvest --mode accurate`,
  `document_store`'s `extract` and `classify` enrichers, and `forge`.
- **The same review and research, called by another program through
  `andamentum-serve`** (see "Serving other programs" below).

`chunker`, `figures`, `proofread` and `typeset` use no model.

The policy landscape is evolving; **confirm the current version** of
each relevant policy before drafting your disclosure. Key sources to
check:

- **COPE** (Committee on Publication Ethics) — position statements on
  AI in peer review and AI authorship.
- **ICMJE** (International Committee of Medical Journal Editors)
  Recommendations — author responsibilities for AI-generated content.
  ICMJE-aligned journals are the largest cluster of medical journals.
- **WAME** (World Association of Medical Editors) — recommendations on
  chatbots and scholarly manuscripts.
- **NIH** Grants Policy Statement; NOT-OD-25-122 on AI in peer review.
- **NHMRC** "Use of generative AI" guidance (Australian funding).
- **ARC** AI use in peer review of ARC schemes.
- **UKRI** generative-AI guidance.
- **ERC / Horizon Europe** rules.
- **Australian Code for the Responsible Conduct of Research** (2018)
  and any AI-specific updates from your institution.
- **Your institution's research-integrity office.**
- **The current policy of the specific journal / publisher / funder**
  whose work you are reviewing or to whom you are submitting.

What `andamentum` marks for you:

- **`whetstone`** stamps every `.docx` it writes with a provenance line
  (tool, version, model) in the document properties and in a separate
  customXml part; `andamentum-whetstone verify-provenance` reads it.
- **`compose`** stamps the same line on every output it renders (the
  `.docx` stamp, or a footer in `.md`, `.html` and `.txt`).
  `--no-provenance` leaves it out, and the `grant` genre refuses that
  flag.
- **`word draft`** adds an AI-use statement to the document, built from
  the run's own record of which model did which step, and stamps the
  file.
- **`compose.bundle`**'s `Bundle.validate()` reports `[ai-drafted]` /
  `[ai-edited]` markers as warnings if you choose to use them in your
  draft; that is a convention, not enforcement.

These marks help a reader trace the output. They are not the
disclosure your journal, funder or institution asks for: write that
yourself.

## Source-access expectations

`harvest`, `deep_research`, and the URL-fetching path used by
`document_store` ingestion all retrieve HTTP(S) URLs.

- **`robots.txt`** is consulted before every external HTTP(S) fetch
  via `harvest` and `deep_research`. The host's `/robots.txt` is
  fetched on first encounter, cached in-process, and parsed by
  Python's stdlib `RobotFileParser`. A `Disallow` rule matching the
  request path raises `FetchError`; a missing or unreachable
  `robots.txt` is treated as permissive (RFC-aligned default).
- **Paywalled academic publishers** (Elsevier, Springer Nature,
  Wiley, IEEE, ACM, NEJM, JAMA, Cell Press, Nature, Science / AAAS)
  are gated by hostname suffix. Fetches to these hosts are refused
  unless the caller passes the host into the surface API's
  `tdm_allowed_hosts` argument or to `andamentum-harvest --tdm-host` —
  the caller's explicit attestation that they hold a TDM licence
  for that publisher. Bulk extraction without a TDM licence is
  contractually prohibited by these publishers.
- **User-Agent** identifies the tool by name and version, with a
  contact URL pointing at the project repository. Do not
  impersonate a browser.
- **Rate limiting and attribution** for source APIs (PubMed,
  arXiv, Europe PMC, ChEMBL, Open Targets, Monarch, ClinicalTrials.gov,
  OpenAlex) is the user's responsibility. See the per-provider notes
  in the README's "Acknowledgements" section.

## Data fabrication

`andamentum.figures` is a deterministic plotting wrapper around
matplotlib. It plots whatever numbers you give it. It does not
generate, modify, or "AI-enhance" data points.

- Auto-applied visual decisions (horizontal bar flip, log scale,
  sort order, x-tick rotation) are listed in
  `FigureResult.advisor_notes`. **Mirror these in your figure
  caption** so reviewers can see what was decided automatically.
- `andamentum.vision_critique` produces a small-model heuristic in
  bounded JSON. The `confidence` field is the model's self-report,
  not a calibrated probability. Do not cite vision_critique output
  as an authoritative figure-quality verdict in a peer review or
  correction.

## Cloud inference

Whenever you select a non-local model (`openai:*`, `anthropic:*`,
`bedrock:*`, `gemini:*`, etc.), the full document or query content
is sent to that provider. Consider whether the input contains
patient data, embargoed research data, NDA / MTA / DUA-covered
material, or anything else your institution's data-classification
policy restricts.

- **Local-only operation** is supported end-to-end via Ollama
  models (`ollama:*`). Use this for any input that should not leave
  your machine — and for `andamentum-whetstone`, add `--offline`
  (no network call besides the model): its default run looks up the
  draft's reference entries in Crossref (the entries only, never the
  draft's text), and `--offline` also refuses a web address as the
  input.
- Tiered cloud-call gates (interactive prompt for `andamentum-whetstone`;
  TTY-aware one-time stderr warning for `andamentum-research` and
  `andamentum-epistemic`; silent for the pipeline CLIs) are planned
  for a future release.

## Audit log (opt-in, partial)

andamentum ships a local audit-log facility
(`andamentum.core.audit_log.log_cloud_call`) intended to record cloud
LLM calls to a file as a paper trail for institutional questions. **It
is off by default** and writes nothing unless the calling code passes
`log_path`, a path you choose:

```python
from andamentum.core.audit_log import log_cloud_call

log_cloud_call(log_path="/path/you/choose/andamentum-audit.log", cli_name="mytool", operation="review", model="anthropic:claude-haiku-4-5", content=text)
```

When invoked it appends one line per call:

```
2026-05-16T14:23:01Z whetstone panel anthropic:claude-haiku-4-5 sha256:abc123 6234B
```

The file is created with `0o600` permissions on first write at the
exact path you specified — no XDG default, no hidden directory in your
home.

> **Status: not yet wired into the pipelines.** The function above is a
> building block; the sub-module LLM call sites do not call it yet, so
> passing a path in your own code does **not** currently produce a complete
> record of every cloud call. Automatic, pipeline-wide invocation is
> planned for a future release, alongside the cloud-call gates. Until
> then, treat it as an API your own code can call, not a guarantee.

## Serving other programs

`andamentum-serve` lets other programs on your machine search your
document store, review a note with whetstone, apply the edits you
accept, and run research, over HTTP.

- **It listens on 127.0.0.1 only**, and no flag changes that.
- **It answers only the caller that sends the shared secret.** The
  server will not start without `ANDAMENTUM_SERVE_SECRET` (at least 32
  characters) in its environment, and every request must send it as
  `Authorization: Bearer <secret>`; any other request gets 401 and
  nothing runs. 127.0.0.1 keeps other machines out, but not other
  programs on this one: an agent's sandbox could reach the port
  directly and skip the checks of the program that forwards for it.
  Give the secret to that one program only, and make a new one if it
  leaks (`openssl rand -hex 32`). It is never a flag, because a flag
  shows in `ps` and in shell history.
- **The caller names the model in every request.** A cloud model gets
  the full note or question, so the "Cloud inference" section above
  applies to every call. A program that forwards notes for an agent
  decides where they go; check what it sends.
- **Every procedure call is kept under `--out`** (`request.json` with
  the note, and `result.json` or `error.json`). That folder holds your
  notes in plain text: keep it where you keep the notes themselves.
- **The confidentiality tripwire still runs.** A note marked as
  material received under confidentiality is refused (HTTP 422), as on
  the command line. There is no `--confirm-own-draft` over HTTP.
- **A note is reviewed as the text sent**, never opened as a file path
  or fetched as a web address, and search results leave out where
  each document came from.

## Reporting misuse

The MIT license permits any use technically. Socially-responsible
projects benefit from hearing about misuse patterns. Please file
issues at the project repository (see [`CITATION.cff`](./CITATION.cff)
for the canonical URL once published).

## Module-specific responsible-use documents

- `src/andamentum/whetstone/RESPONSIBLE_USE.md` — whetstone-specific
  guidance: peer-review prohibition, data classification, novelty
  check warnings, suggested ICMJE-style disclosure wording.
