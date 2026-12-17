"""One cached OpenAI call: the same model, settings and input never bill twice.

The cache key is the SHA-256 of the model id, reasoning effort, output format
and the full input. A finished call's output text and usage are saved under
``$REAP_DATA/extraction/model_cache/<key>.json``; a failed call is not cached.

Exports: ``get_call_key``, ``get_cached_call``.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from report_collection.guards import FLEX_FACTOR, PRICES

from fast_extraction.schemas import ModelCall
from fast_extraction.store import get_data_dir, get_now, set_text


def get_call_key(model: str, effort: str, fmt: dict[str, Any] | None, content: Any) -> str:
    """Cache key of a call. Pure."""
    blob = json.dumps(
        {"model": model, "effort": effort, "format": fmt, "input": content}, sort_keys=True
    )
    return hashlib.sha256(blob.encode()).hexdigest()


FLEX_WAITS = (15, 45, 90)  # seconds to wait before retrying when Flex is unavailable


def _get_response(client: Any, kwargs: dict[str, Any]) -> Any:
    """One API call; when Flex is unavailable, wait and retry, then use standard processing.

    Side effects: OpenAI API calls; sleeps between retries.
    """
    for wait in (*FLEX_WAITS, None):
        try:
            return client.responses.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - only the Flex refusal is retried here
            if kwargs.get("service_tier") != "flex" or "flex_unavailable" not in str(exc):
                raise
            if wait is None:
                kwargs = {k: v for k, v in kwargs.items() if k != "service_tier"}
                return client.responses.create(**kwargs)
            time.sleep(wait)
    raise AssertionError("unreachable")


def get_cached_call(
    client: Any,
    model: str,
    effort: str,
    content: Any,
    fmt: dict[str, Any] | None,
    purpose: str,
    doc_id: str,
    part: str,
    service_tier: str = "default",
) -> tuple[str, ModelCall, bool]:
    """Run one Responses API call, or return its cached result.

    ``content`` is the ``input`` of the call (a string or a message list);
    ``fmt`` is a ``text.format`` JSON schema block, or None for plain text.
    Returns (output text, call record, whether it came from the cache).
    Failures are returned as a record with ``error`` set and empty text.
    ``service_tier='flex'`` asks for half-price Flex processing; the tier is
    not part of the cache key, since it does not change what is asked.

    Side effects: OpenAI API call; reads and writes the cache.
    """
    key = get_call_key(model, effort, fmt, content)
    path = get_data_dir("model_cache") / f"{key}.json"
    if path.is_file():
        saved = json.loads(path.read_text("utf-8"))
        return saved["text"], ModelCall.model_validate(saved["call"]), True
    if model not in PRICES:
        raise SystemExit(f"no listed price for {model}; add it to report_collection.guards.PRICES")
    start = time.time()
    kwargs: dict[str, Any] = {"model": model, "input": content, "reasoning": {"effort": effort}}
    if service_tier != "default":
        kwargs["service_tier"] = service_tier
    if fmt is not None:
        kwargs["text"] = {"format": fmt}
    try:
        r = _get_response(client, kwargs)
        text = r.output_text or ""
        tin, tout = int(r.usage.input_tokens), int(r.usage.output_tokens)
        error = "" if r.status == "completed" else f"status {r.status}: {getattr(r, 'incomplete_details', '')}"
        billed = str(getattr(r, "service_tier", None) or service_tier)
    except Exception as exc:  # noqa: BLE001 - a failed call is recorded, not fatal
        text, tin, tout, error, billed = "", 0, 0, f"{type(exc).__name__}: {exc}"[:400], service_tier
    pin, pout = PRICES[model]
    if billed == "flex":
        pin, pout = pin * FLEX_FACTOR, pout * FLEX_FACTOR
    call = ModelCall(
        key=key,
        purpose=purpose,
        doc_id=doc_id,
        part=part,
        model=model,
        reasoning_effort=effort,
        service_tier=billed,
        input_tokens=tin,
        output_tokens=tout,
        cost_usd=round((tin * pin + tout * pout) / 1e6, 6),
        seconds=round(time.time() - start, 1),
        error=error,
        at=get_now(),
    )
    if not error:
        set_text(path, json.dumps({"text": text, "call": call.model_dump()}))
    return text, call, False
