"""Timestamp normalization utilities handling mixed s/ms/us/ns units and UTC+8 alignment."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

UTC = timezone.utc
UTC8 = timezone(timedelta(hours=8))

_DT_PATTERNS = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y/%m/%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
)


def scale_numeric_epoch_to_seconds(value: float) -> float:
    """Convert a numeric Unix timestamp in s, ms, us, or ns to seconds."""
    abs_val = abs(value)
    if abs_val >= 1e17:
        return value / 1e9
    if abs_val >= 1e14:
        return value / 1e6
    if abs_val >= 1e11:
        return value / 1e3
    return float(value)


def to_epoch_seconds(
    value: Any,
    *,
    default_tz: timezone = UTC8,
    reference_date: Optional[str] = None,
) -> float:
    """Convert any supported timestamp representation to Unix epoch seconds.

    Handles:
    - int / float / numeric strings in s, ms, us, or ns;
    - ISO-8601 strings (with ``Z`` or explicit offset) and naive ``YYYY-MM-DD HH:MM:SS`` strings;
    - ``HH:MM:SS`` or ``HH:MM`` time-of-day strings when ``reference_date`` (``YYYY-MM-DD``) is given;
    - ``datetime`` and ``pd.Timestamp`` instances.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        raise ValueError("Cannot convert None/NaN to epoch seconds.")

    if isinstance(value, (int, float, np.integer, np.floating)):
        return scale_numeric_epoch_to_seconds(float(value))

    if isinstance(value, pd.Timestamp):
        dt = value.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_tz)
        return dt.timestamp()

    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=default_tz)
        return dt.timestamp()

    text = str(value).strip()
    if not text:
        raise ValueError("Empty timestamp string.")

    # Pure numeric string (int or float)
    try:
        return scale_numeric_epoch_to_seconds(float(text))
    except ValueError:
        pass

    # Time-of-day shorthand (e.g. "14:05:00") with reference_date
    if reference_date and re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", text):
        parts = text.split(":")
        if len(parts) == 2:
            text = f"{reference_date} {parts[0].zfill(2)}:{parts[1]}:00"
        else:
            text = f"{reference_date} {parts[0].zfill(2)}:{parts[1]}:{parts[2]}"

    # ISO-8601 with trailing Z or timezone offset
    iso_candidate = text.replace("Z", "+00:00") if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_tz)
        return dt.timestamp()
    except ValueError:
        pass

    for fmt in _DT_PATTERNS:
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=default_tz)
            return dt.timestamp()
        except ValueError:
            continue

    raise ValueError(f"Unrecognized timestamp format: {value!r}")


def normalize_timestamp_series(
    series: pd.Series, *, default_tz: timezone = UTC8
) -> pd.Series:
    """Vectorized conversion of a timestamp Series (s/ms/us/ns or datetime strings) to float seconds."""
    if len(series) == 0:
        return pd.Series(dtype="float64")

    if pd.api.types.is_datetime64_any_dtype(series):
        s = series
        if s.dt.tz is None:
            s = s.dt.tz_localize(default_tz)
        return s.astype("int64").astype("float64") / 1e9

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        vals = numeric.to_numpy(dtype="float64")
        abs_vals = np.abs(vals)
        # Scale element-wise to handle even mixed s/ms columns cleanly
        out = vals.copy()
        ns_mask = abs_vals >= 1e17
        us_mask = (~ns_mask) & (abs_vals >= 1e14)
        ms_mask = (~ns_mask) & (~us_mask) & (abs_vals >= 1e11)
        out[ns_mask] /= 1e9
        out[us_mask] /= 1e6
        out[ms_mask] /= 1e3
        return pd.Series(out, index=series.index, dtype="float64")

    return pd.Series(
        [to_epoch_seconds(v, default_tz=default_tz) for v in series],
        index=series.index,
        dtype="float64",
    )


def format_timestamp(ts_seconds: float, *, tz: timezone = UTC8) -> str:
    """Format epoch seconds as 'YYYY-MM-DD HH:MM:SS' in the requested timezone (default UTC+8)."""
    return datetime.fromtimestamp(float(ts_seconds), tz=tz).strftime("%Y-%m-%d %H:%M:%S")


_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_MONTH_NAMES_RE = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
# Matches "March 20, 2022", "Apr. 11, 2020", "March 4th, 2021"
_ENG_MDY_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_NAMES_RE})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?(?:,)?\s+(?P<year>\d{{4}})\b",
    re.IGNORECASE,
)
# Matches "20 March 2022", "4th Mar, 2021"
_ENG_DMY_RE = re.compile(
    rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?P<mon>{_MONTH_NAMES_RE})\.?(?:,)?\s+(?P<year>\d{{4}})\b",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b")
_TIME_TOKEN_RE = re.compile(
    r"(?<!\d)(\d{1,2}:\d{2}(?::\d{2})?)(?:\s*(AM|PM))?(?!\d)",
    re.IGNORECASE,
)


def _extract_dates_in_order(text: str) -> list[str]:
    """Extract all calendar dates (ISO or English month formats) as ``YYYY-MM-DD`` in text order."""
    found: list[tuple[int, str]] = []
    for m in _ISO_DATE_RE.finditer(text):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        found.append((m.start(), f"{y:04d}-{mo:02d}-{d:02d}"))
    for m in _ENG_MDY_RE.finditer(text):
        mo = _MONTH_MAP[m.group("mon").lower()]
        d, y = int(m.group("day")), int(m.group("year"))
        found.append((m.start(), f"{y:04d}-{mo:02d}-{d:02d}"))
    for m in _ENG_DMY_RE.finditer(text):
        mo = _MONTH_MAP[m.group("mon").lower()]
        d, y = int(m.group("day")), int(m.group("year"))
        found.append((m.start(), f"{y:04d}-{mo:02d}-{d:02d}"))
    found.sort(key=lambda item: item[0])
    # Deduplicate overlapping matches at identical positions
    dates: list[str] = []
    last_pos = -10
    for pos, d_str in found:
        if pos - last_pos >= 4:
            dates.append(d_str)
            last_pos = pos
    return dates


def _normalize_clock_token(clock: str, meridiem: Optional[str]) -> str:
    parts = clock.split(":")
    h = int(parts[0])
    mi = int(parts[1])
    sec = int(parts[2]) if len(parts) == 3 else 0
    if meridiem:
        mer = meridiem.upper()
        if mer == "PM" and h < 12:
            h += 12
        elif mer == "AM" and h == 12:
            h = 0
    return f"{h:02d}:{mi:02d}:{sec:02d}"


def parse_openrca_time_window(
    instruction: str, *, default_tz: timezone = UTC8
) -> tuple[Optional[float], Optional[float]]:
    """Extract (window_start, window_end) epoch seconds from an OpenRCA instruction string.

    Supports:
    - ISO datetimes: ``2021-03-04 14:00:00`` .. ``2021-03-04 14:30:00``
    - English month dates (full or abbreviated, MDY or DMY):
      ``March 20, 2022, from 09:00 to 09:30``, ``On March 4, 2021, between 18:00 and 18:30``,
      ``April 11, 2020, from 00:00 to 00:30``, ``20 Mar 2022 23:30 to 00:00``
    - Cross-midnight single-date windows (automatically adds 86400s when ``end <= start``).
    """
    text = str(instruction or "")
    # Pattern 1: two full ISO datetimes "YYYY-MM-DD HH:MM(:SS) ... YYYY-MM-DD HH:MM(:SS)"
    full_dts = re.findall(r"\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}(?::\d{2})?", text)
    if len(full_dts) >= 2:
        t0 = to_epoch_seconds(full_dts[0].replace("/", "-"), default_tz=default_tz)
        t1 = to_epoch_seconds(full_dts[1].replace("/", "-"), default_tz=default_tz)
        if t1 <= t0:
            t1 += 86400.0
        return t0, t1

    # Pattern 2: one or two calendar dates (ISO or English month) + two HH:MM(:SS) time tokens
    dates = _extract_dates_in_order(text)
    time_matches = list(_TIME_TOKEN_RE.finditer(text))
    if dates and len(time_matches) >= 2:
        d0 = dates[0]
        d1 = dates[1] if len(dates) >= 2 else dates[0]
        c0 = _normalize_clock_token(time_matches[0].group(1), time_matches[0].group(2))
        c1 = _normalize_clock_token(time_matches[1].group(1), time_matches[1].group(2))
        t0 = to_epoch_seconds(f"{d0} {c0}", default_tz=default_tz)
        t1 = to_epoch_seconds(f"{d1} {c1}", default_tz=default_tz)
        if t1 <= t0:
            t1 += 86400.0
        return t0, t1

    return None, None
