# data/

Local benchmark data. Everything in this folder except this file is ignored by git
(`data/*` in the repository `.gitignore`) and must never be committed, published or
attached to a release: the datasets belong to their authors, and several carry no
licence that allows redistribution. The folder holds data only for local evaluation.

Each dataset has its own folder, `data/benchmarks/<dataset>/`, with a `PROVENANCE.md`
(source URL, pinned revision, download date, files with sizes and sha256, the licence as
declared with the page it was read from, the citation the authors ask for, and the usage
rule). Derived files (indexes, extracts) are listed there as derived. Results computed from
a dataset go in a folder beside it or under the experiment's output directory, also
ignored; reports may quote counts and scores, never records.

Fetch a dataset with the command named below; each command writes its `PROVENANCE.md`.

## benchmarks/litsearch

- What: the 597 queries of LitSearch and the `corpus_clean` configuration (titles,
  abstracts and citation ids of 64,183 papers; the full-text column and the `corpus_s2orc`
  configuration are not downloaded), with a BM25 and citation index built from it.
- Source: https://huggingface.co/datasets/princeton-nlp/LitSearch, pinned revision
  `9573fb284a1026c998df47024b888a163f0f0e25` (see `PROVENANCE.md` there for the hash of
  every file).
- Licence status: the Hugging Face dataset declares no licence; the code repository
  (https://github.com/princeton-nlp/LitSearch) is MIT; the corpus derives from S2ORC, which
  its official page (https://github.com/allenai/s2orc) states is released under ODC-By 1.0.
  The papers keep their authors' and publishers' rights. Treated as: local evaluation only,
  do not redistribute.
- Citation: Ajith, Xia, Chevalier, Goyal, Chen, Gao. LitSearch: A Retrieval Benchmark for
  Scientific Literature Search. Empirical Methods in Natural Language Processing (EMNLP),
  2024. The S2ORC authors ask for Lo, Wang, Neumann, Kinney, Weld. S2ORC: The Semantic
  Scholar Open Research Corpus. ACL 2020, https://doi.org/10.18653/v1/2020.acl-main.447.
- Fetch: `uv run python -m andamentum.deep_research.bench download litsearch-local
  --dir data/benchmarks/litsearch` (needs the `bench-data` extra: pyarrow).
- Used by: `deep_research`, the `litsearch-local` set of the bench and the
  `local_corpus` source.

## questions

- What: the cases of `python -m andamentum.core.questions.bench`, written to
  `data/questions/<task>/` (`cases/` from `fetch`, `run/` from `run`). Each `source.json`
  records the URL, the licence as stated, the date and the sha256. Downloaded locally,
  never committed; reports may quote counts and scores, never records.
- `claim-supported`: SciFact dev claims and abstracts,
  https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz (Wadden et al.,
  EMNLP 2020). The Hugging Face card (allenai/scifact) declares cc-by-nc-2.0; the GitHub
  repository states no licence. Non-commercial: local evaluation only.
- `sentence-role`: CSAbstruct dev,
  https://raw.githubusercontent.com/allenai/sequential_sentence_classification/master/data/CSAbstruct/dev.jsonl
  (Cohan et al., EMNLP 2019). The Hugging Face card (allenai/csabstruct) declares apache-2.0.
- `sentence-role-pubmed`: PubMed 20k RCT dev,
  https://raw.githubusercontent.com/Franck-Dernoncourt/pubmed-rct/master/PubMed_20k_RCT/dev.txt
  (Dernoncourt and Lee, IJCNLP 2017). The repository states no licence for the data and
  says that some abstracts may be protected by copyright: local evaluation only.
- `sentence-role-invented`: no download; the cases are invented and ship with the package.
- Fetch: `uv run python -m andamentum.core.questions.bench fetch --task claim-supported
  -o data/questions/claim-supported/cases`.
- Used by: `core.questions`.

## benchmarks/ai_scientist

- What: the ten example papers of The AI Scientist, each with the text of the paper
  (`review_ai_scientist/parsed_ai_papers/manual_papers/*.txt`), its `notes.txt` and the
  result file of every run (`run_*/final_info.json`). Model-written papers that ship
  their own result files, so a wrong number can be planted and checked by code.
- Source: https://github.com/SakanaAI/AI-Scientist, pinned commit
  `1de1dbc1f4ee2c5f61e9c94348d55eb51d7fa2eb`, sparse checkout of two folders.
- Licence status: the repository's `LICENSE` is The AI Scientist Source Code License,
  version 1.0, based on the Responsible AI Source Code License v1.1; it requires the
  licence with any distribution and forbids named uses. Treated as: local evaluation
  only; no text of these papers in a committed file, a test, a report or a commit message.
- Citation: Lu, Lu, Lange, Foerster, Clune, Ha. The AI Scientist: Towards Fully Automated
  Open-Ended Scientific Discovery. arXiv:2408.06292.
- Fetch: `uv run python benchmarks/unify/bench.py fetch --set ai_scientist`.
- Used by: `benchmarks/unify`, the reviewer measure with sources.

## benchmarks/paperaudit

- What: 20 ICLR 2025 papers of PaperAudit as parsed text (`paper_final.json`) with the
  set's own find-and-replace error records (`paper_synth_gpt-5-2025-08-07.json`). No
  PDFs, no image folders.
- Source: https://huggingface.co/datasets/mayiwen/PaperAudit_Dataset, pinned revision
  `5bfb78951414d014608aeb487992ad0665a6f607`.
- Licence status: the dataset card declares apache-2.0; the papers are conference
  submissions and keep their authors' rights. Treated as: local evaluation only, do not
  redistribute. The error records were written by a model and not checked by a person.
- Citation: the dataset card names none.
- Fetch: `uv run python benchmarks/unify/bench.py fetch --set paperaudit`.
- Used by: `benchmarks/unify`, the reviewer measure without sources.

## benchmarks/paperwritingbench

- What: 27 projects of PaperWritingBench, each with the sparse idea, the experimental
  log, the figure captions and the published PDF (CVPR 2025 or ICLR 2025). The members
  are read from `datasets.zip` (1.1 GB) by byte range. `reference.md` beside a PDF is
  derived (`fetch --convert TIER`).
- Source: https://huggingface.co/datasets/yiwen-song/PaperWritingBench, pinned revision
  `fbcfcafd042184ca954954b08dfcb92bd7942b51`.
- Licence status: the dataset card declares apache-2.0; the PDFs keep their own rights.
  Treated as: local evaluation only, do not redistribute.
- Citation: Song, Song, Pfister, Yoon. PaperOrchestra: A Multi-Agent Framework for
  Automated AI Research Paper Writing. arXiv:2604.05018.
- Fetch: `uv run python benchmarks/unify/bench.py fetch --set paperwritingbench`.
- Used by: `benchmarks/unify`, the writer measure.
