"""media_ai_toolkit.llm_resilience — Exponential backoff & 5-tier LLM JSON repair utilities."""

import json
import re
import time
from typing import Callable, Optional


def retry_with_backoff(fn: Callable, retries: int = 4, base_delay: float = 3.0, log_fn: Optional[Callable[[str], None]] = None):
    """Retry transient network, rate-limit, and 5xx API failures with exponential backoff."""
    retryable_patterns = (
        "503", "429", "unavailable", "resource_exhausted", "overloaded",
        "10054", "forcibly closed", "readerror", "remote host", "connection", "timeout", "reset",
    )
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as e:
            err_msg = str(e).lower()
            is_retryable = any(p in err_msg for p in retryable_patterns)
            if attempt < retries and is_retryable:
                delay = base_delay * (2 ** attempt)
                if log_fn:
                    log_fn(f"Transient API error (attempt {attempt + 1}/{retries}): {e}. Retrying in {delay:.0f}s...")
                time.sleep(delay)
            else:
                raise


def ensure_list_of_dicts(data) -> list[dict]:
    """Normalize parsed JSON (wrapped dict or single item) into a list of dicts."""
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("clips", "segments", "moments", "highlights", "results", "data", "items"):
            val = data.get(key)
            if isinstance(val, list):
                return [x for x in val if isinstance(x, dict)]
        if any(k in data for k in ("start", "end", "title")):
            return [data]
    return []


def repair_truncated_json_array(text: str) -> list[dict]:
    """Extract all complete JSON object dicts from a truncated JSON array."""
    objs = []
    depth = 0
    in_str = False
    escape = False
    start_idx = None

    for i, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start_idx = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                candidate = text[start_idx : i + 1]
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        objs.append(parsed)
                except json.JSONDecodeError:
                    fixed = re.sub(r',\s*([\]}])', r'\1', candidate)
                    try:
                        parsed = json.loads(fixed)
                        if isinstance(parsed, dict):
                            objs.append(parsed)
                    except json.JSONDecodeError:
                        pass
                start_idx = None
    return objs


def parse_llm_json(raw_text: str) -> list[dict]:
    """Multi-tier resilient JSON parser for LLM outputs."""
    if not raw_text:
        return []
    clean = raw_text.strip()
    if clean.startswith("```"):
        clean = re.sub(r'^```(?:json)?\s*\n?', '', clean, flags=re.IGNORECASE)
        clean = re.sub(r'\n?```\s*$', '', clean).strip()
    try:
        return ensure_list_of_dicts(json.loads(clean))
    except json.JSONDecodeError:
        pass
    clean_no_commas = re.sub(r',\s*([\]}])', r'\1', clean)
    try:
        return ensure_list_of_dicts(json.loads(clean_no_commas))
    except json.JSONDecodeError:
        pass
    m = re.search(r'(\[[\s\S]*\])', clean_no_commas)
    if m:
        try:
            return ensure_list_of_dicts(json.loads(m.group(1)))
        except json.JSONDecodeError:
            pass
    repaired = repair_truncated_json_array(clean_no_commas)
    if repaired:
        return repaired
    raise json.JSONDecodeError("Could not parse or repair LLM JSON response", clean, 0)
