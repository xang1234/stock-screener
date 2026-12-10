"""Data-only codecs for Redis cache payloads (issue #434).

Cache payloads used to be pickled, so anyone able to write to the cache Redis
could run code in API and worker processes. These codecs only ever build plain
numbers, strings, dates and numpy numeric buffers.

Every payload starts with a magic prefix. Anything else, including a legacy
pickle, decodes to ``None`` and is treated as a cache miss: the DB tier
refills it in the new format, so no pickle decoder is ever needed.
"""

from __future__ import annotations

import json
import struct
import zlib
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

# SSCF2 zlib-compresses the buffers and stores a midnight tz-naive index as
# int32 days. SSCF1 (raw buffers) still decodes, so frames cached before an
# upgrade stay hits until their TTL.
_FRAME_MAGIC = b"SSCF2\n"
_FRAME_MAGIC_V1 = b"SSCF1\n"
_DICT_MAGIC = b"SSCD1\n"
_HEADER_LEN = struct.Struct("<I")
_NUMERIC_KINDS = frozenset("fiub")
_UNITS_PER_DAY = {"s": 86_400, "ms": 86_400_000, "us": 86_400_000_000, "ns": 86_400_000_000_000}
_INDEX_DTYPES = {"days": np.dtype("<i4"), "stamps": np.dtype("<i8")}
_INT32 = np.iinfo(np.int32)
# A cached frame is tens of kB; a header claiming more is malformed. Checked
# before inflating, so a small payload cannot claim gigabytes.
_MAX_FRAME_BYTES = 64 * 1024 * 1024
_DATE_TAG = "$date"
_DATETIME_TAG = "$datetime"


# ── Price frames: JSON header + numpy column buffers ─────────────────────


def _numeric_column(frame: pd.DataFrame, name: Any) -> np.ndarray:
    values = frame[name].to_numpy()
    if values.dtype.kind not in _NUMERIC_KINDS:
        try:
            values = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype="float64")
        except (TypeError, ValueError) as exc:
            raise TypeError(f"column {name!r} is not numeric") from exc
    return np.ascontiguousarray(values)


def _index_buffer(index: pd.DatetimeIndex) -> tuple[str, np.ndarray]:
    """Whole days since the epoch when that is lossless, else the raw stamps."""
    stamps = index.asi8
    if index.tz is None:
        days, remainder = np.divmod(stamps, _UNITS_PER_DAY[index.unit])
        if not remainder.any() and (
            not len(days) or (days.min() >= _INT32.min and days.max() <= _INT32.max)
        ):
            return "days", days.astype(_INDEX_DTYPES["days"])
    return "stamps", stamps


def encode_frame(frame: pd.DataFrame) -> bytes:
    """Encode an OHLCV frame with a DatetimeIndex; raise TypeError otherwise."""
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError(f"expected a DatetimeIndex, got {type(index).__name__}")
    if not all(isinstance(name, str) for name in frame.columns):
        raise TypeError("column names must be strings")
    if not frame.columns.is_unique:
        raise TypeError("column names must be unique")
    if index.name is not None and not isinstance(index.name, str):
        raise TypeError("index name must be a string")
    columns = [(name, _numeric_column(frame, name)) for name in frame.columns]
    index_encoding, index_values = _index_buffer(index)
    header = json.dumps({
        "rows": len(frame),
        "unit": index.unit,
        "index": index_encoding,
        "tz": str(index.tz) if index.tz is not None else None,
        "freq": index.freqstr,
        "name": index.name,
        "columns": [[name, values.dtype.str] for name, values in columns],
        "attrs": _to_json(frame.attrs),  # e.g. the price cache's coverage stamp
    }).encode()
    body = b"".join([index_values.tobytes(), *(values.tobytes() for _, values in columns)])
    return b"".join([
        _FRAME_MAGIC,
        _HEADER_LEN.pack(len(header)),
        header,
        zlib.compress(body, 1),
    ])


def decode_frame(data: bytes | None) -> pd.DataFrame | None:
    """Decode an SSCF2 or SSCF1 frame; ``None`` for any other format (a cache miss).

    A payload in either format that is malformed raises ValueError, which the
    cache readers also treat as a miss.
    """
    if not data or not data.startswith((_FRAME_MAGIC, _FRAME_MAGIC_V1)):
        return None
    try:
        return _decode_frame(data, compressed=data.startswith(_FRAME_MAGIC))
    except (struct.error, KeyError, TypeError, IndexError, OverflowError, zlib.error) as exc:
        raise ValueError(f"malformed frame payload: {exc}") from exc


def _inflate(payload: bytes, size: int) -> bytes:
    """Decompress exactly ``size`` bytes; more or less is a malformed payload."""
    # The header fixes the size, so a crafted payload cannot inflate past it.
    inflater = zlib.decompressobj()
    body = inflater.decompress(payload, size or 1)  # 0 would mean no limit
    if len(body) != size or not inflater.eof or inflater.unconsumed_tail or inflater.unused_data:
        raise ValueError("frame payload size does not match its header")
    return body


def _decode_frame(data: bytes, *, compressed: bool) -> pd.DataFrame:
    offset = len(_FRAME_MAGIC)
    (header_len,) = _HEADER_LEN.unpack_from(data, offset)
    offset += _HEADER_LEN.size
    meta = json.loads(data[offset:offset + header_len], object_hook=_from_json)
    offset += header_len
    rows = int(meta["rows"])
    if rows < 0:
        raise ValueError("negative row count in frame payload")
    unit = meta["unit"]
    if unit not in _UNITS_PER_DAY:
        raise ValueError(f"unsupported index unit {unit!r}")
    index_encoding = meta.get("index", "stamps")
    if index_encoding not in _INDEX_DTYPES:
        raise ValueError(f"unsupported index encoding {index_encoding!r}")
    dtypes = [_INDEX_DTYPES[index_encoding]] + [np.dtype(dtype) for _, dtype in meta["columns"]]
    for dtype in dtypes:
        if dtype.kind not in _NUMERIC_KINDS:
            raise ValueError(f"unsupported column dtype {dtype.str!r}")
    size = rows * sum(dtype.itemsize for dtype in dtypes)
    if size > _MAX_FRAME_BYTES:
        raise ValueError(f"frame payload claims {size} bytes")
    body = _inflate(data[offset:], size) if compressed else data[offset:]
    if len(body) != size:
        raise ValueError("frame payload size does not match its header")
    buffers, position = [], 0
    for dtype in dtypes:
        buffers.append(np.frombuffer(body, dtype=dtype, count=rows, offset=position))
        position += dtype.itemsize * rows

    stamps = buffers[0]
    if index_encoding == "days":
        # numpy wraps out-of-range days silently when it converts the unit.
        limit = np.iinfo(np.int64).max // _UNITS_PER_DAY[unit]
        if rows and (stamps.min() < -limit or stamps.max() > limit):
            raise ValueError(f"day count out of range for unit {unit!r}")
        stamps = stamps.astype("datetime64[D]").astype(f"datetime64[{unit}]")
    else:
        stamps = stamps.view(f"datetime64[{unit}]")
    columns = {name: values for (name, _), values in zip(meta["columns"], buffers[1:])}
    index = pd.DatetimeIndex(stamps, name=meta["name"])
    if meta["tz"] is not None:
        index = index.tz_localize("UTC").tz_convert(meta["tz"])
    if meta.get("freq"):
        index.freq = meta["freq"]  # pandas checks it matches the stamps
    frame = pd.DataFrame(columns, index=index)
    frame.attrs = meta.get("attrs") or {}
    return frame


# ── Dict payloads: JSON with tagged dates ────────────────────────────────


def _to_json(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.generic):
        return _to_json(value.item())
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, datetime):  # before date: datetime subclasses date
        return {_DATETIME_TAG: value.isoformat()}
    if isinstance(value, date):
        return {_DATE_TAG: value.isoformat()}
    if isinstance(value, dict):
        encoded = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"dict key {key!r} is not a string")
            encoded[key] = _to_json(item)
        return encoded
    if isinstance(value, (list, tuple)):
        return [_to_json(item) for item in value]
    raise TypeError(f"cannot cache a {type(value).__name__} value")


def _from_json(obj: dict) -> Any:
    if len(obj) == 1:
        if _DATE_TAG in obj:
            return date.fromisoformat(obj[_DATE_TAG])
        if _DATETIME_TAG in obj:
            return datetime.fromisoformat(obj[_DATETIME_TAG])
    return obj


def encode_dict(payload: dict) -> bytes:
    """Encode a JSON-like dict (dates kept as dates); raise TypeError otherwise."""
    return _DICT_MAGIC + json.dumps(_to_json(payload), separators=(",", ":")).encode()


def decode_dict(data: bytes | None) -> dict | None:
    """Decode a dict; ``None`` for payloads in any other format (a cache miss)."""
    if not data or not data.startswith(_DICT_MAGIC):
        return None
    return json.loads(data[len(_DICT_MAGIC):], object_hook=_from_json)
