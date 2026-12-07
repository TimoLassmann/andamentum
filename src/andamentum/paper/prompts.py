"""The instructions of the draft call and the rules the revision loop keeps.

General for any paper built on the authors' own data; nothing here names a
field, a journal or a project.
"""

from __future__ import annotations

RULES = """\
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

{RULES}

Return the paper only, in markdown, with no remarks before or after it."""
