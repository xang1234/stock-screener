"""SEC Form 8-K item taxonomy and EDGAR daily-index parser.

Deterministic port of ``sec-8k-item-taxonomy.ts`` and ``sec-daily-index.ts``
from xang1234/market-agent. Items arrive either as numeric codes from the
submissions API (``"2.02,9.01"``) or as titles from a full-submission header
(``"Results of Operations and Financial Condition"``); both resolve through
one code table so persisted rows look the same whichever path produced them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

# Recognized item codes -> (event type, claimable). 9.01 (Financial Statements
# and Exhibits) rides along on most 8-Ks, so it is recorded but not surfaced.
ITEM_TAXONOMY: dict[str, tuple[str, bool]] = {
    "1.01": ("material_agreement", True),
    "1.02": ("material_agreement", True),
    "1.03": ("bankruptcy", True),
    "2.01": ("m_and_a", True),
    "2.02": ("guidance_update", True),
    "3.01": ("delisting", True),
    "4.01": ("auditor_change", True),
    "4.02": ("restatement", True),
    "5.02": ("officer_change", True),
    "9.01": ("material_event", False),
}

# Codes outside the table (7.01, 8.01, ...) still count as a claimable event.
UNKNOWN_ITEM: tuple[str, bool] = ("material_event", True)

# Normalized prefixes of the official Form 8-K item titles. Prefix matching
# tolerates SEC's trailing-clause variants, e.g. 5.02's long suffix.
ITEM_DESCRIPTION_PREFIXES: tuple[tuple[str, str], ...] = (
    ("entry into a material definitive agreement", "1.01"),
    ("termination of a material definitive agreement", "1.02"),
    ("bankruptcy or receivership", "1.03"),
    ("completion of acquisition or disposition", "2.01"),
    ("results of operations and financial condition", "2.02"),
    ("creation of a direct financial obligation", "2.03"),
    ("costs associated with exit or disposal", "2.05"),
    ("material impairments", "2.06"),
    ("notice of delisting", "3.01"),
    ("unregistered sales of equity securities", "3.02"),
    ("material modification to rights of security holders", "3.03"),
    ("changes in registrant's certifying accountant", "4.01"),
    ("non-reliance on previously issued financial statements", "4.02"),
    ("departure of directors", "5.02"),
    ("amendments to articles of incorporation or bylaws", "5.03"),
    ("submission of matters to a vote of security holders", "5.07"),
    ("regulation fd disclosure", "7.01"),
    ("other events", "8.01"),
    ("financial statements and exhibits", "9.01"),
)

EVENT_TYPE_LABELS: dict[str, str] = {
    "bankruptcy": "Bankruptcy / Receivership",
    "delisting": "Delisting Notice",
    "restatement": "Financial Restatement",
    "m_and_a": "M&A / Acquisition",
    "auditor_change": "Auditor Change",
    "officer_change": "Director or Officer Change",
    "guidance_update": "Earnings / Results",
    "material_agreement": "Material Agreement",
    "material_event": "Other Material Event",
}

# Most severe first; the order of EVENT_TYPE_LABELS is the priority order.
EVENT_PRIORITY: tuple[str, ...] = tuple(EVENT_TYPE_LABELS)

_CODE_LIST = re.compile(r"[\d.,\s]+")


@dataclass(frozen=True, slots=True)
class Item8kClassification:
    item_code: str | None
    # Raw title, kept only for an unrecognized item so the row stays auditable.
    item_description: str | None
    event_type: str
    label: str
    claimable: bool


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _classified(code: str | None, description: str | None) -> Item8kClassification:
    event_type, claimable = ITEM_TAXONOMY.get(code, UNKNOWN_ITEM) if code else UNKNOWN_ITEM
    return Item8kClassification(
        item_code=code,
        item_description=description,
        event_type=event_type,
        label=EVENT_TYPE_LABELS[event_type],
        claimable=claimable,
    )


def item_code_for_description(description: str) -> str | None:
    normalized = _normalize(description)
    for prefix, code in ITEM_DESCRIPTION_PREFIXES:
        if normalized.startswith(prefix):
            return code
    return None


def _item_tokens(items: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for raw in items:
        text = (raw or "").strip()
        if _CODE_LIST.fullmatch(text):
            tokens.extend(part.strip() for part in text.split(","))
        else:
            tokens.append(text)
    return [token for token in tokens if token]


def classify_8k_items(items: Sequence[str]) -> list[Item8kClassification]:
    """Classify numeric codes, comma-joined code lists or header titles.

    De-duplicates preserving first-seen order. A filing with no item data is
    one generic, claimable material event rather than a silent drop.
    """

    seen: set[str] = set()
    out: list[Item8kClassification] = []
    for token in _item_tokens(items):
        is_code = _CODE_LIST.fullmatch(token) is not None
        code = token if is_code else item_code_for_description(token)
        key = code or f"desc:{_normalize(token)}"
        if key in seen:
            continue
        seen.add(key)
        out.append(_classified(code, None if code else token))
    return out or [_classified(None, None)]


def pick_primary_event(classifications: Sequence[Item8kClassification]) -> tuple[str, bool]:
    """The most severe claimable event type, or boilerplate when none is claimable."""

    claimable = {item.event_type for item in classifications if item.claimable}
    for event_type in EVENT_PRIORITY:
        if event_type in claimable:
            return event_type, True
    return "material_event", False


# --- EDGAR daily master index -------------------------------------------------
# Pipe-delimited rows ``CIK|Company Name|Form Type|Date Filed|File Name`` where
# File Name points at the full submission, e.g.
# ``edgar/data/320193/0000320193-26-000050.txt``.

_ACCESSION_FROM_PATH = re.compile(r"(\d{10}-\d{2}-\d{6})\.txt$")


@dataclass(frozen=True, slots=True)
class FilingIndexEntry:
    cik: int
    company: str
    form: str
    filed_date: str
    file_name: str
    accession: str


def derive_accession(file_name: str) -> str:
    match = _ACCESSION_FROM_PATH.search(file_name.strip())
    if match is None:
        raise ValueError(f'derive_accession: no accession in file_name "{file_name}"')
    return match.group(1)


def parse_master_index(text: str) -> list[FilingIndexEntry]:
    entries: list[FilingIndexEntry] = []
    for raw_line in text.splitlines():
        # Data rows have exactly 5 fields and a positive numeric CIK; the
        # banner, column header and dashed rule are skipped.
        fields = raw_line.strip().split("|")
        if len(fields) != 5:
            continue
        try:
            cik = int(fields[0].strip())
        except ValueError:
            continue
        file_name = fields[4].strip()
        if cik <= 0 or not _ACCESSION_FROM_PATH.search(file_name):
            continue
        entries.append(
            FilingIndexEntry(
                cik=cik,
                company=fields[1].strip(),
                form=fields[2].strip(),
                filed_date=fields[3].strip(),
                file_name=file_name,
                accession=derive_accession(file_name),
            )
        )
    return entries
