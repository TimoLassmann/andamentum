"""Measure a closed question before a gate is set: ``python -m
andamentum.core.questions.bench {fetch,prepare,run,report}``.

Every case is put to both the decision model and the LLM (``Gate.shadow()``),
the records are kept, and the report says whether a lower step is safe and
better for that question. Not an installed command and not in
``andamentum.TOOLS``. The questions are named by dotted path and imported when
used, so ``core`` has no static import of another sub-module.
"""
