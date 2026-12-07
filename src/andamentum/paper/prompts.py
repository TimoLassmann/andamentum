"""The instructions of the two writing calls and the criteria of the comparison.

General for any paper built on the authors' own data; nothing here names a
field, a journal or a project.
"""

from __future__ import annotations

from andamentum.llm_judge import Criterion

_RULES = """\
Rules:
- Every result you state must follow from the tables or the notes. Read the \
tables yourself and decide what they show: the description says what the \
authors expect, and the data may show more, less or something else. Report \
what the data show.
- Every number you write must be in the inputs. You may round it, and you may \
write a proportion as a percentage. Do not compute new statistics.
- Do not invent results, methods, data or references. Where the paper needs a \
reference, write [CITE: what the reference must support]. Where information is \
missing, write [TO FILL: what is needed].
- Write for the audience and the length that the description names.
- Write markdown: the title as `# Title`, each section as `## Section`. Use a \
markdown table in the Results where it helps the reader."""

WRITE_INSTRUCTIONS = f"""\
You write the first complete draft of a research paper from a project folder: \
the authors' description of the work, their notes, and their result tables. \
Write the whole paper: title, abstract, introduction, methods, results and \
discussion.

{_RULES}

Return the paper only, in markdown, with no remarks before or after it."""

REVISE_INSTRUCTIONS = f"""\
You revise a research paper. You get the project folder it was written from, \
the current paper, and a reviewer's findings. Make the paper better: answer \
each finding where the inputs allow it, and keep what already works. A finding \
that needs information the inputs do not hold gets a [TO FILL: ...] marker or \
is left alone; never invent to satisfy a reviewer.

{_RULES}

Return the whole revised paper only, in markdown, with no remarks before or \
after it."""

CRITERIA = [
    Criterion(
        name="argument",
        description="The paper asks a clear question, and its conclusions follow "
        "from the results it reports, with no overclaiming.",
    ),
    Criterion(
        name="consistency",
        description="Claims, numbers and terms agree across the abstract, the "
        "results and the discussion.",
    ),
    Criterion(
        name="methods",
        description="A reader could repeat the analysis from the methods as written.",
    ),
    Criterion(
        name="clarity",
        description="The paper is clear and well structured for its stated audience, "
        "and the length fits its stated target.",
    ),
]
