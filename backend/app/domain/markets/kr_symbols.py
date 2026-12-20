"""KRX local code format."""

from __future__ import annotations

import re

# Four digits, then two characters that are digits or letters (005930, 0001A0,
# 02826K, 0220WL). I, O, Q and U are left out: none of the 425 codes with a letter
# in fifth place in KRX's 2026-12-20 share and ETF listings uses one.
_KR_LOCAL_CODE_RE = re.compile(r"[0-9]{4}[0-9A-HJ-NPR-TV-Z]{2}")


def is_kr_local_code(token: str) -> bool:
    return _KR_LOCAL_CODE_RE.fullmatch(token) is not None
