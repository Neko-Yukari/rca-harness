"""100% official-aligned OpenRCA 1.0 scorer (microsoft/OpenRCA main/evaluate.py) + strict formatter.

Key official scorer behaviors faithfully reproduced:
1. Regex extraction requires exact key order inside each JSON object:
   ``"root cause occurrence datetime"`` -> ``"root cause component"`` -> ``"root cause reason"``
   with no extraneous keys.
2. Time match tolerance: ``abs(t1 - t2).total_seconds() <= 60`` (format ``%Y-%m-%d %H:%M:%S``).
3. Exact string match on ``component`` and ``reason``.
4. Strict fault-count equality (``prediction_length == scoringpoints_length``); mismatch yields 0.0.
5. Multi-fault optimal alignment via ``itertools.permutations``.
6. Strict Accuracy (``score == 1.0``) and Partial Accuracy (mean of rounded 2-decimal scores),
   plus cross-benchmark ``component_top1`` and Easy/Middle/Hard breakdown by ``task_index``.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Optional, Sequence

from rca_eval.schema import RootCauseItem

# Official regex from microsoft/OpenRCA/main/evaluate.py lines 19-24
OFFICIAL_PREDICT_PATTERN = re.compile(
    r'{\s*'
    r'(?:"root cause occurrence datetime":\s*"(.*?)")?,?\s*'
    r'(?:"root cause component":\s*"(.*?)")?,?\s*'
    r'(?:"root cause reason":\s*"(.*?)")?\s*}'
)

OFFICIAL_COMPONENT_PATTERN = re.compile(
    r"The (?:\d+-th|only) predicted root cause component is ([^\n]+)"
)
OFFICIAL_REASON_PATTERN = re.compile(
    r"The (?:\d+-th|only) predicted root cause reason is ([^\n]+)"
)
OFFICIAL_TIME_PATTERN = re.compile(
    r"The (?:\d+-th|only) root cause occurrence time is within 1 minutes \(i\.e\., <=1min\) of ([^\n]+)"
)

ORDERED_KEYS: tuple[tuple[str, str], ...] = (
    ("datetime", "root cause occurrence datetime"),
    ("component", "root cause component"),
    ("reason", "root cause reason"),
)


@dataclass
class OpenRCASingleResult:
    score: float
    strict_correct: bool
    passing_criteria: list[str]
    failing_criteria: list[str]
    prediction_length: int
    scoringpoints_length: int
    component_hit: Optional[bool]
    reason_hit: Optional[bool]
    time_hit: Optional[bool]
    component_top1: Optional[bool]
    parsed_predictions: list[dict[str, str]] = field(default_factory=list)


@dataclass
class OpenRCADatasetResult:
    total: int
    strict_correct_count: int
    strict_accuracy: float
    partial_accuracy: float
    component_top1: float
    component_accuracy: float
    reason_accuracy: float
    time_accuracy: float
    by_difficulty: dict[str, dict[str, float]] = field(default_factory=dict)
    per_case: list[OpenRCASingleResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "strict_correct_count": self.strict_correct_count,
            "strict_accuracy": round(self.strict_accuracy, 6),
            "partial_accuracy": round(self.partial_accuracy, 6),
            "component_top1": round(self.component_top1, 6),
            "component_accuracy": round(self.component_accuracy, 6),
            "reason_accuracy": round(self.reason_accuracy, 6),
            "time_accuracy": round(self.time_accuracy, 6),
            "by_difficulty": self.by_difficulty,
        }


def _time_within_60s(time1_str: str, time2_str: str) -> bool:
    fmt = "%Y-%m-%d %H:%M:%S"
    try:
        t1 = datetime.strptime(time1_str.strip(), fmt)
        t2 = datetime.strptime(time2_str.strip(), fmt)
    except ValueError:
        return False
    return abs((t1 - t2).total_seconds()) <= 60.0


def evaluate_openrca_single(prediction: str, scoring_points: str) -> OpenRCASingleResult:
    """Evaluate a single OpenRCA prediction strictly following official ``main/evaluate.py``."""
    pred_text = str(prediction or "")
    sp_text = str(scoring_points or "")

    predict_matches = OFFICIAL_PREDICT_PATTERN.findall(pred_text)
    predict_results: list[dict[str, str]] = []
    for datetime_str, component, reason in predict_matches:
        predict_results.append(
            {
                "root cause occurrence datetime": datetime_str,
                "root cause component": component,
                "root cause reason": reason,
            }
        )

    prediction_length = len(predict_results)
    components = [c.strip() for c in OFFICIAL_COMPONENT_PATTERN.findall(sp_text)]
    reasons = [r.strip() for r in OFFICIAL_REASON_PATTERN.findall(sp_text)]
    times = [t.strip() for t in OFFICIAL_TIME_PATTERN.findall(sp_text)]

    scoringpoints_length = max(len(components), len(reasons), len(times))
    scores_num = len(components) + len(reasons) + len(times)

    scores_get = 0
    passing_criteria: list[str] = []
    best_comp_hits = 0
    best_reason_hits = 0
    best_time_hits = 0

    if scoringpoints_length > 0 and scoringpoints_length == prediction_length:
        best_score = -1
        for perm in itertools.permutations(predict_results):
            current_score = 0
            current_passing: list[str] = []
            c_hits = 0
            r_hits = 0
            t_hits = 0
            for i in range(scoringpoints_length):
                if len(components) == scoringpoints_length:
                    if perm[i]["root cause component"] == components[i]:
                        current_score += 1
                        c_hits += 1
                        current_passing.append(components[i])
                if len(reasons) == scoringpoints_length:
                    if perm[i]["root cause reason"] == reasons[i]:
                        current_score += 1
                        r_hits += 1
                        current_passing.append(reasons[i])
                if len(times) == scoringpoints_length:
                    if _time_within_60s(times[i], perm[i]["root cause occurrence datetime"]):
                        current_score += 1
                        t_hits += 1
                        current_passing.append(times[i])
            if current_score > best_score:
                best_score = current_score
                passing_criteria = current_passing
                best_comp_hits = c_hits
                best_reason_hits = r_hits
                best_time_hits = t_hits
        scores_get = max(0, best_score)

    failing_criteria = list(set(components + reasons + times) - set(passing_criteria))
    final_score = (scores_get / scores_num) if scores_num > 0 else 0.0
    bin_score = round(final_score, 2)

    # Cross-benchmark Top-1 component hit: whether first predicted component matches any GT component
    comp_top1: Optional[bool] = None
    if components:
        first_pred_comp = (
            predict_results[0]["root cause component"].strip() if predict_results else ""
        )
        comp_top1 = first_pred_comp in set(components)

    comp_hit = (best_comp_hits == len(components)) if components else None
    reason_hit = (best_reason_hits == len(reasons)) if reasons else None
    time_hit = (best_time_hits == len(times)) if times else None

    return OpenRCASingleResult(
        score=bin_score,
        strict_correct=(bin_score == 1.0),
        passing_criteria=passing_criteria,
        failing_criteria=failing_criteria,
        prediction_length=prediction_length,
        scoringpoints_length=scoringpoints_length,
        component_hit=comp_hit,
        reason_hit=reason_hit,
        time_hit=time_hit,
        component_top1=comp_top1,
        parsed_predictions=predict_results,
    )


def _task_difficulty(task_index: Optional[str]) -> str:
    if not task_index:
        return "unknown"
    m = re.search(r"_(\d+)$", str(task_index).strip())
    if not m:
        return "unknown"
    idx = int(m.group(1))
    if idx <= 3:
        return "easy"
    if idx <= 6:
        return "middle"
    return "hard"


def evaluate_openrca_dataset(
    predictions: Sequence[str],
    scoring_points_list: Sequence[str],
    task_indices: Optional[Sequence[str]] = None,
) -> OpenRCADatasetResult:
    """Evaluate a list of OpenRCA predictions and report Strict, Partial, Component Top-1, and tier stats."""
    if len(predictions) != len(scoring_points_list):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(scoring_points_list)} scoring_points."
        )
    if task_indices is not None and len(task_indices) != len(predictions):
        raise ValueError("task_indices length must match predictions length.")

    per_case = [
        evaluate_openrca_single(pred, sp)
        for pred, sp in zip(predictions, scoring_points_list)
    ]
    n = len(per_case)
    if n == 0:
        return OpenRCADatasetResult(0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    strict_count = sum(1 for r in per_case if r.strict_correct)
    partial_acc = sum(r.score for r in per_case) / n

    comp_top1_vals = [r.component_top1 for r in per_case if r.component_top1 is not None]
    comp_hit_vals = [r.component_hit for r in per_case if r.component_hit is not None]
    reason_hit_vals = [r.reason_hit for r in per_case if r.reason_hit is not None]
    time_hit_vals = [r.time_hit for r in per_case if r.time_hit is not None]

    by_diff: dict[str, dict[str, float]] = {}
    if task_indices is not None:
        buckets: dict[str, list[OpenRCASingleResult]] = {"easy": [], "middle": [], "hard": []}
        for res, tid in zip(per_case, task_indices):
            diff = _task_difficulty(tid)
            buckets.setdefault(diff, []).append(res)
        for diff, items in buckets.items():
            if not items:
                continue
            by_diff[diff] = {
                "total": len(items),
                "strict_accuracy": round(sum(1 for r in items if r.strict_correct) / len(items), 6),
                "partial_accuracy": round(sum(r.score for r in items) / len(items), 6),
            }

    return OpenRCADatasetResult(
        total=n,
        strict_correct_count=strict_count,
        strict_accuracy=strict_count / n,
        partial_accuracy=partial_acc,
        component_top1=(sum(comp_top1_vals) / len(comp_top1_vals)) if comp_top1_vals else 0.0,
        component_accuracy=(sum(comp_hit_vals) / len(comp_hit_vals)) if comp_hit_vals else 0.0,
        reason_accuracy=(sum(reason_hit_vals) / len(reason_hit_vals)) if reason_hit_vals else 0.0,
        time_accuracy=(sum(time_hit_vals) / len(time_hit_vals)) if time_hit_vals else 0.0,
        by_difficulty=by_diff,
        per_case=per_case,
    )


def format_openrca_prediction(
    items: Sequence[RootCauseItem | dict[str, Any]],
    *,
    expected_num_faults: Optional[int] = None,
    asked_fields: Optional[Iterable[str]] = None,
    default_datetime: str = "",
    default_component: str = "",
    default_reason: str = "",
) -> str:
    """Deterministically serialize predictions with locked OpenRCA scorer key order and exact count.

    Always emits JSON objects with keys strictly ordered as:
    ``"root cause occurrence datetime"`` -> ``"root cause component"`` -> ``"root cause reason"``
    and no extraneous keys, eliminating the ``main/evaluate.py`` regex order trap.
    """
    normalized_fields = (
        {f.lower().strip() for f in asked_fields}
        if asked_fields is not None
        else {"datetime", "component", "reason"}
    )

    parsed: list[RootCauseItem] = []
    for raw in items:
        if isinstance(raw, RootCauseItem):
            parsed.append(raw)
        elif isinstance(raw, dict):
            parsed.append(RootCauseItem.from_dict(raw))

    if expected_num_faults is not None and expected_num_faults > 0:
        if len(parsed) > expected_num_faults:
            parsed = parsed[:expected_num_faults]
        while len(parsed) < expected_num_faults:
            parsed.append(
                RootCauseItem(
                    component=default_component,
                    reason=default_reason,
                    occurrence_datetime=default_datetime,
                )
            )
    elif not parsed:
        parsed = [
            RootCauseItem(
                component=default_component,
                reason=default_reason,
                occurrence_datetime=default_datetime,
            )
        ]

    ordered_dicts: list[dict[str, str]] = []
    for item in parsed:
        obj: dict[str, str] = {}
        # Preserve exact official regex order: datetime -> component -> reason
        if "datetime" in normalized_fields:
            obj["root cause occurrence datetime"] = (
                item.occurrence_datetime or default_datetime
            ).strip()
        if "component" in normalized_fields:
            obj["root cause component"] = (item.component or default_component).strip()
        if "reason" in normalized_fields:
            obj["root cause reason"] = (item.reason or default_reason).strip()
        ordered_dicts.append(obj)

    if len(ordered_dicts) == 1:
        return json.dumps(ordered_dicts[0], ensure_ascii=False)
    return json.dumps(ordered_dicts, ensure_ascii=False)


def extract_top_json_blobs(raw_text: str) -> list[Any]:
    """Extract top-level JSON objects/arrays from raw LLM text (with or without fences or leading prose)."""
    text = str(raw_text or "").strip()
    if not text:
        return []

    blobs: list[Any] = []
    # 1. Try fenced markdown blocks first (last block is typically the final answer)
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    for cand in fenced:
        try:
            blobs.append(json.loads(cand.strip()))
        except json.JSONDecodeError:
            pass
    if blobs:
        return blobs

    # 2. Try parsing entire stripped text directly
    try:
        return [json.loads(text)]
    except json.JSONDecodeError:
        pass

    # 3. String-aware balanced {...} / [...] scanner (handles leading/trailing prose without fences)
    depth = 0
    open_ch = ""
    close_ch = ""
    start_idx: Optional[int] = None
    in_string = False
    escape = False

    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue

        if depth == 0:
            if ch in "{[":
                open_ch = ch
                close_ch = "}" if ch == "{" else "]"
                start_idx = i
                depth = 1
        else:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0 and start_idx is not None:
                    snippet = text[start_idx : i + 1]
                    try:
                        blobs.append(json.loads(snippet))
                    except json.JSONDecodeError:
                        pass
                    start_idx = None

    return blobs


def _extract_json_objects_loose(raw_text: str) -> list[dict[str, Any]]:
    """Extract root-cause JSON dict(s) from arbitrary LLM text (unpacking ``root_causes`` wrappers)."""
    objs: list[dict[str, Any]] = []
    for blob in extract_top_json_blobs(raw_text):
        if isinstance(blob, dict):
            if isinstance(blob.get("root_causes"), list):
                objs.extend(x for x in blob["root_causes"] if isinstance(x, dict))
            else:
                objs.append(blob)
        elif isinstance(blob, list):
            objs.extend(x for x in blob if isinstance(x, dict))
    return objs


def repair_openrca_prediction_string(
    raw_prediction: str,
    *,
    expected_num_faults: Optional[int] = None,
    asked_fields: Optional[Iterable[str]] = None,
    default_datetime: str = "",
    default_component: str = "",
    default_reason: str = "",
) -> str:
    """Repair scrambled-key / extra-field LLM JSON into strict OpenRCA scorer-compliant JSON."""
    objs = _extract_json_objects_loose(raw_prediction)
    items: list[RootCauseItem] = []
    for obj in objs:
        comp = (
            obj.get("root cause component")
            or obj.get("component")
            or obj.get("service")
            or obj.get("root_cause_component")
            or ""
        )
        reason = (
            obj.get("root cause reason")
            or obj.get("reason")
            or obj.get("fault_type")
            or obj.get("fault_kind")
            or obj.get("root_cause_reason")
            or ""
        )
        dt = (
            obj.get("root cause occurrence datetime")
            or obj.get("occurrence_datetime")
            or obj.get("datetime")
            or obj.get("time")
            or obj.get("timestamp")
            or ""
        )
        if comp or reason or dt:
            items.append(
                RootCauseItem(
                    component=str(comp).strip(),
                    reason=str(reason).strip(),
                    occurrence_datetime=str(dt).strip(),
                )
            )
    return format_openrca_prediction(
        items,
        expected_num_faults=expected_num_faults,
        asked_fields=asked_fields,
        default_datetime=default_datetime,
        default_component=default_component,
        default_reason=default_reason,
    )
