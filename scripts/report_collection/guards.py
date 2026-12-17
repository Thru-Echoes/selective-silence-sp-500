"""Spending and failure guards for model steps, so a bad run stops early.

A step records every model call in its guard. The guard stops the step when
the money spent reaches the step's budget, or when too many calls in a row
fail (a broken schema or an outage would otherwise fail every call). Prices
are per million tokens; a model without a price is refused, not counted as
free.

Exports: ``PRICES``, ``FLEX_FACTOR``, ``PRICE_NOTE``, ``get_cost_usd``, ``RunGuard``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

# Listed prices per million tokens (input, output). gpt-6.1 prices are from
# third-party listings checked on 18 November 2026; gpt-6.2-sol had no
# published price on that date and is assumed equal to gpt-6.1-sol. The
# OpenAI usage dashboard is the authority. Web-search calls are billed
# separately and are counted, not priced. gpt-6-luna and gpt-5.4-mini are
# Standard short-context rates from OpenAI's pricing page
# (developers.openai.com/api/docs/pricing), read on 19 November 2026, which
# also lists gpt-6.1-terra at 1 / 5. Flex and Batch processing are half these
# rates on that page (FLEX_FACTOR).
PRICES: dict[str, tuple[float, float]] = {
    "gpt-6.1-terra": (1.0, 5.0),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6.2-sol": (2.0, 10.0),
}
FLEX_FACTOR = 0.5
PRICE_NOTE = (
    "token cost at listed prices per million tokens (gpt-6.1-terra 1 in / 5 out; "
    "gpt-6.1-sol and gpt-6.2-sol 2 in / 10 out, the latter assumed); web-search fees excluded"
)


def get_cost_usd(
    rows: Iterable[Mapping[str, Any]], prices: Mapping[str, tuple[float, float]] = PRICES
) -> float:
    """Token cost of model-call records. Pure. Raises KeyError for an unpriced model."""
    total = 0.0
    for r in rows:
        pin, pout = prices[r["model"]]
        total += r.get("input_tokens", 0) / 1e6 * pin + r.get("output_tokens", 0) / 1e6 * pout
    return total


class RunGuard:
    """Tracks one step's spending and consecutive failures.

    State is genuinely needed here (a running total), so this is a small class.
    """

    def __init__(
        self,
        model: str,
        max_usd: float,
        max_consecutive_errors: int = 8,
        max_searches: int | None = None,
    ) -> None:
        if model not in PRICES:
            raise SystemExit(f"no price for model {model}; add it to PRICES before running")
        self.model = model
        self.max_usd = max_usd
        self.max_consecutive_errors = max_consecutive_errors
        self.spent_usd = 0.0
        self.calls = 0
        self.errors = 0
        self.consecutive_errors = 0
        self.max_searches = max_searches
        self.searches = 0

    def record(self, input_tokens: int, output_tokens: int, error: bool, searches: int = 0) -> None:
        """Add one call's tokens, web searches and outcome."""
        self.calls += 1
        self.searches += searches
        self.spent_usd += get_cost_usd(
            [{"model": self.model, "input_tokens": input_tokens, "output_tokens": output_tokens}]
        )
        if error:
            self.errors += 1
            self.consecutive_errors += 1
        else:
            self.consecutive_errors = 0

    def stop_reason(self) -> str | None:
        """Why the step must stop now, or None to continue."""
        if self.spent_usd >= self.max_usd:
            return f"budget reached: {self.spent_usd:.2f} of {self.max_usd:.2f} USD"
        if self.max_searches is not None and self.searches >= self.max_searches:
            return f"web-search cap reached: {self.searches} of {self.max_searches}"
        if self.consecutive_errors >= self.max_consecutive_errors:
            return f"{self.consecutive_errors} model calls failed in a row"
        return None
