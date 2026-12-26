"""Can the web be searched? Checked before a live run starts.

Only the means is checked: the isolated Chrome can be started. An engine that gives
no usable answer shows per search, as an outage of that cell.
"""

from __future__ import annotations

import sys

from andamentum.deep_research.browser import BrowserUnavailable, ensure_image


class WebSearchDown(RuntimeError):
    """The web cannot be searched; web work must not start."""


async def require_browser() -> str:
    """The image of the isolated Chrome, built now when missing; ``WebSearchDown``
    when Apple's container tool does not run or the image cannot be built."""
    try:
        return await ensure_image(
            progress=lambda line: print(line, file=sys.stderr, flush=True)
        )
    except BrowserUnavailable as error:
        raise WebSearchDown(str(error)) from error
