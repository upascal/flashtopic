"""OpenRouter-compatible async LLM gateway: bounded concurrency, retry, structured output.

Secrets are library-clean: ``load_dotenv()`` searches from the cwd upward (no hard-coded
project root), then falls back to the real environment — so it works equally from a
``.env`` (copy ``.env.example``) or from CI/cloud env vars. You can also override
programmatically with :func:`configure_llm`. Only the labeling / prevalence-judge stages
need a key; the clustering core runs secret-free.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Any

import openai
from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

# usecwd: the caller's project .env, not one beside this file (the default search starts here).
load_dotenv(find_dotenv(usecwd=True))  # harmless if absent

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_config = {
    "api_key": os.environ.get("OPENROUTER_API_KEY"),
    "base_url": os.environ.get("OPENROUTER_BASE_URL", _DEFAULT_BASE_URL),
}
_client: AsyncOpenAI | None = None
_client_loop = None


def configure_llm(*, api_key: str | None = None, base_url: str | None = None) -> None:
    """Override the API key and/or base URL programmatically (resets the client)."""
    global _client
    if api_key is not None:
        _config["api_key"] = api_key
    if base_url is not None:
        _config["base_url"] = base_url
    _client = None


def get_client() -> AsyncOpenAI:
    """The client for the running event loop. Its connection pool belongs to the loop that
    first used it, so each ``asyncio.run`` gets a new client: reusing one after its loop has
    closed fails with "Event loop is closed" (e.g. a sweep followed by n-gram tagging)."""
    global _client, _client_loop
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if _client is not None and loop is not None and _client_loop is not loop:
        _client = None
    if _client is None:
        key = _config["api_key"] or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(
                "OPENROUTER_API_KEY not set. Set the env var, add it to a .env "
                "(see .env.example), or call configure_llm(api_key=...). Only the LLM "
                "labeling / prevalence-judge stages need it — clustering runs without a key."
            )
        _client, _client_loop = AsyncOpenAI(base_url=_config["base_url"], api_key=key), loop
    return _client


_semaphore: asyncio.Semaphore | None = None
_semaphore_limit: int = 5


def configure_concurrency(limit: int) -> None:
    """Set the in-flight LLM-call cap (resets the semaphore)."""
    global _semaphore, _semaphore_limit
    _semaphore_limit, _semaphore = limit, None


_semaphore_loop = None


def _get_semaphore() -> asyncio.Semaphore:
    """The in-flight cap for the running event loop (a new one per loop, so a script can make
    several ``asyncio.run`` calls)."""
    global _semaphore, _semaphore_loop
    loop = asyncio.get_running_loop()
    if _semaphore is None or _semaphore_loop is not loop:
        _semaphore, _semaphore_loop = asyncio.Semaphore(_semaphore_limit), loop
    return _semaphore


# Approximate per-1M-token prices for cost telemetry only; unknown models → 0.
# OpenRouter billing is the ground truth. Override with set_pricing if you care.
_PRICING: dict[str, tuple[float, float]] = {
    "deepseek/deepseek-v3.2": (0.27, 1.10),
    "google/gemini-3-flash": (0.50, 3.00),
    "google/gemini-3-pro": (3.50, 10.50),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "anthropic/claude-sonnet-4.6": (3.00, 15.00),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
}


def set_pricing(model: str, input_per_m: float, output_per_m: float) -> None:
    _PRICING[model] = (input_per_m, output_per_m)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = _PRICING.get(model, (0.0, 0.0))
    return input_tokens / 1_000_000 * in_price + output_tokens / 1_000_000 * out_price


def billed_cost_usd(usage: dict | None) -> float | None:
    """What OpenRouter charged for one call, from a response's ``usage`` block.

    BYOK keys report ``cost`` 0 and the provider's charge as ``upstream_inference_cost``.
    None when the response carries no cost, so callers can fall back to the estimate.
    """
    if not usage:
        return None
    upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
    cost = usage.get("cost")
    if usage.get("is_byok") or not cost:
        cost = upstream if upstream is not None else cost
    return float(cost) if cost is not None else None


@dataclass
class Usage:
    """Running totals of real API calls (cache hits never reach here), per model."""
    calls: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


USAGE: dict[str, Usage] = {}


def record_usage(model: str, input_tokens: int = 0, output_tokens: int = 0,
                 cost_usd: float = 0.0, *, ok: bool = True) -> None:
    u = USAGE.setdefault(model, Usage())
    u.calls += 1
    u.failed += 0 if ok else 1
    u.input_tokens += input_tokens
    u.output_tokens += output_tokens
    u.cost_usd += cost_usd


def usage_snapshot() -> dict[str, Usage]:
    return {m: Usage(**vars(u)) for m, u in USAGE.items()}


def _response_cost(model: str, resp: Any, in_tok: int, out_tok: int) -> float:
    usage = getattr(resp, "usage", None)
    billed = billed_cost_usd(getattr(usage, "model_extra", None) or None) if usage else None
    return billed if billed is not None else estimate_cost_usd(model, in_tok, out_tok)


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    error: str | None = None
    # max_tokens of the call that produced this result; larger than requested when a cut-off
    # response was retried with more room (see _TRUNCATION_GROWTH).
    max_tokens: int | None = None
    truncated: bool = False  # the returned text stopped at max_tokens


def _backoff(attempt: int) -> float:
    return min(2**attempt + random.random(), 30.0)


# A response that stops at max_tokens is retried once with this much more room (capped).
# Reasoning tokens count against max_tokens on many models, so a schema answer that fits
# easily can still be cut off; retrying with the same budget would only fail again.
_TRUNCATION_GROWTH = 4
_TRUNCATION_CAP = 16000


def _grown(max_tokens: int) -> int | None:
    """The larger budget to retry a cut-off response with, or None if the cap leaves no room."""
    new = min(max_tokens * _TRUNCATION_GROWTH, _TRUNCATION_CAP)
    return new if new > max_tokens else None


@dataclass
class _Spent:
    """Tokens and cost of earlier attempts in one call, so the result reports all of it."""
    cost: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, in_tok: int, out_tok: int, cost: float) -> None:
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.cost += cost

    def result(self, text: str, model: str, error: str | None = None,
               max_tokens: int | None = None, truncated: bool = False) -> "LLMResult":
        return LLMResult(text, model, self.input_tokens, self.output_tokens, self.cost,
                         error, max_tokens, truncated)


def _cut_off(resp: Any) -> bool:
    try:
        return resp.choices[0].finish_reason == "length"
    except (AttributeError, IndexError):
        return False


async def _create(client: AsyncOpenAI, model: str, system_prompt: str, user_prompt: str, *,
                  temperature: float, max_tokens: int, reasoning: dict | None,
                  response_format: dict | None = None, extra_body: dict | None = None) -> Any:
    kw: dict[str, Any] = {}
    if response_format is not None:
        kw["response_format"] = response_format
    body = dict(extra_body or {})
    if reasoning is not None:  # OpenRouter's unified field, e.g. {"enabled": False} or {"effort": "low"}
        body["reasoning"] = reasoning
    if body:
        kw["extra_body"] = body
    return await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_prompt},
                  {"role": "user", "content": user_prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        **kw,
    )


async def call_llm_text(
    system_prompt: str,
    user_prompt: str,
    model: str,
    *,
    temperature: float = 0.3,
    max_tokens: int = 2000,
    max_attempts: int = 6,
    reasoning: dict | None = None,
    extra_body: dict | None = None,
) -> LLMResult:
    """One LLM call returning raw text; retries on transient errors.

    ``reasoning`` is passed through as OpenRouter's ``reasoning`` field; None leaves the
    model's default. ``extra_body`` adds other fields to the request body (e.g. OpenRouter's
    ``provider`` routing); a ``reasoning`` argument wins over one inside it. A response cut
    off at ``max_tokens`` is retried once with more room (not when ``max_tokens`` is already
    at the cap); if that is cut off too, the partial text comes back with ``truncated=True``.
    Tokens and cost cover every attempt the call paid for, not only the last.
    """
    client, sem = get_client(), _get_semaphore()
    last_err: Exception | None = None
    grown = False
    spent = _Spent()
    for attempt in range(max_attempts):
        try:
            async with sem:
                resp = await _create(client, model, system_prompt, user_prompt,
                                     temperature=temperature, max_tokens=max_tokens,
                                     reasoning=reasoning, extra_body=extra_body)
            text = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
            out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
            cost = _response_cost(model, resp, in_tok, out_tok)
            record_usage(model, in_tok, out_tok, cost, ok=bool(text))
            spent.add(in_tok, out_tok, cost)
            cut = _cut_off(resp)
            bigger = _grown(max_tokens) if cut and not grown and attempt < max_attempts - 1 else None
            if bigger:
                max_tokens, grown = bigger, True
                continue
            if not text:
                if attempt < max_attempts - 1 and not cut:
                    await asyncio.sleep(_backoff(attempt))
                    continue
                return spent.result("", model,
                                    f"truncated at max_tokens={max_tokens}" if cut else "empty_response",
                                    max_tokens, cut)
            return spent.result(text, model, None, max_tokens, cut)
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError) as e:
            last_err = e
            if attempt < max_attempts - 1:
                await asyncio.sleep(_backoff(attempt))
                continue
        except openai.APIError as e:
            last_err = e
            break
    record_usage(model, ok=False)
    return spent.result("", model, failure_message(last_err))


# Failures worth retrying later: the call itself was fine, the service or network was not.
TRANSIENT_ERRORS = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                    openai.InternalServerError)
TRANSIENT_MARK = "llm_call_failed: transient "


def failure_message(err: BaseException | None) -> str:
    """The ``error`` text of a failed call: ``llm_call_failed: transient <Type>: ...`` when a
    later retry may succeed (rate limit, network, timeout, 5xx), else ``llm_call_failed: ...``."""
    if err is None:
        return "unknown"
    kind = f"transient {type(err).__name__}: " if isinstance(err, TRANSIENT_ERRORS) else ""
    return f"llm_call_failed: {kind}{str(err)[:200]}"


def is_transient(error: str | None) -> bool:
    """Whether an ``error`` text (from a result, or quoted inside a longer message) says a later
    retry may succeed. Validation failures, bad requests and auth errors are not transient."""
    return bool(error) and TRANSIENT_MARK in error


async def call_llm_structured(
    system_prompt: str,
    user_prompt: str,
    model: str,
    response_model: type[BaseModel],
    *,
    temperature: float = 0.2,
    max_tokens: int = 2000,
    max_attempts: int = 6,
    reasoning: dict | None = None,
) -> tuple[BaseModel | None, LLMResult]:
    """One LLM call returning a parsed Pydantic instance via JSON-schema mode.

    ``reasoning`` is passed through as OpenRouter's ``reasoning`` field; None leaves the
    model's default (which for some models spends output tokens before the JSON). A response
    cut off at ``max_tokens`` is retried once with more room (not when ``max_tokens`` is already
    at the cap); if that is cut off too, the call stops there (``error`` says so) rather than
    paying for identical retries. Tokens and cost cover every attempt the call paid for.

    NOTE: keep response models free of numeric ``ge``/``le`` constraints — some
    providers reject ``minimum``/``maximum`` on number types in structured output.
    """
    client, sem = get_client(), _get_semaphore()
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": response_model.__name__, "schema": response_model.model_json_schema()},
    }
    last_err: Exception | None = None
    grown = False
    spent = _Spent()
    for attempt in range(max_attempts):
        try:
            async with sem:
                resp = await _create(client, model, system_prompt, user_prompt,
                                     temperature=temperature, max_tokens=max_tokens,
                                     reasoning=reasoning, response_format=response_format)
            text = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
            out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
            cost = _response_cost(model, resp, in_tok, out_tok)
            record_usage(model, in_tok, out_tok, cost, ok=bool(text))
            spent.add(in_tok, out_tok, cost)
            cut = _cut_off(resp)
            raw = spent.result(text, model, None, max_tokens, cut)
            if cut:
                bigger = _grown(max_tokens) if not grown and attempt < max_attempts - 1 else None
                if bigger:
                    max_tokens, grown = bigger, True
                    continue
                raw.error = f"truncated at max_tokens={max_tokens}"
                return None, raw
            if not text:
                if attempt < max_attempts - 1:
                    await asyncio.sleep(_backoff(attempt))
                    continue
                raw.error = "empty_response"
                return None, raw
            try:
                return response_model.model_validate_json(text), raw
            except (ValidationError, json.JSONDecodeError) as ve:
                if attempt < max_attempts - 1:
                    last_err = ve
                    await asyncio.sleep(1.0)
                    continue
                raw.error = f"validation_failed: {str(ve)[:200]}"
                return None, raw
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError) as e:
            last_err = e
            if attempt < max_attempts - 1:
                await asyncio.sleep(_backoff(attempt))
                continue
        except openai.APIError as e:
            last_err = e
            break
    record_usage(model, ok=False)
    return None, spent.result("", model, failure_message(last_err))


def parse_json_from_text(text: str) -> Any:
    """Extract JSON from text — bare or fenced ```json blocks."""
    if not text:
        raise ValueError("empty text")
    m = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    return json.loads(text)
