"""Gemini request building, response checking and Batch API jobs, shared by the window
engine and the bake-off (eval/bakeoff.py).

One request description serves both modes:
  - realtime: `sdk_config(...)` -> types.GenerateContentConfig for client.aio.models.generate_content
  - batch:    `rest_request(...)` -> one JSONL line for client.batches.create (half price)

Token usage is returned as {"input", "output", "thinking", "cached"}. Thinking tokens are
billed as output, so cost reports add them in (the legacy stages only counted
candidates_token_count, which leaves thinking out).
"""

import json
import os
import time

from google.genai import types

from config.constants import BATCH_DISCOUNT, BATCH_POLL_SECONDS, MODEL_PRICES
from utils.rate_limit import MaxTokensError, SafetyBlockedError

_SAFETY_CATEGORIES = [
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
]
_DONE_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED",
                "JOB_STATE_EXPIRED", "JOB_STATE_PAUSED"}


# --------------------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------------------- #
def price_for(model: str) -> tuple:
    """(input, output) USD per 1M tokens for `model`; falls back to the legacy constants."""
    from config.constants import GEMINI_INPUT_COST_PER_1M, GEMINI_OUTPUT_COST_PER_1M
    for name, price in MODEL_PRICES.items():
        if (model or "").startswith(name):
            return price
    return (GEMINI_INPUT_COST_PER_1M, GEMINI_OUTPUT_COST_PER_1M)


def cost_usd(model: str, usage: dict, batch: bool = False) -> float:
    p_in, p_out = price_for(model)
    cost = (usage.get("input", 0) * p_in
            + (usage.get("output", 0) + usage.get("thinking", 0)) * p_out) / 1_000_000
    return cost * (BATCH_DISCOUNT if batch else 1.0)


def add_usage(total: dict, usage: dict) -> None:
    for k in ("input", "output", "thinking", "cached"):
        total[k] = total.get(k, 0) + (usage.get(k) or 0)


# --------------------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------------------- #
def sdk_config(system_instruction: str, schema: dict, *, thinking_level: str = "",
               temperature=None, max_output_tokens: int = None) -> types.GenerateContentConfig:
    kwargs = dict(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=types.Schema.model_validate(schema),
        safety_settings=[types.SafetySetting(category=c, threshold="OFF")
                         for c in _SAFETY_CATEGORIES],
    )
    if thinking_level:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_level.upper())
    if temperature is not None:
        kwargs["temperature"] = temperature
    if max_output_tokens:
        kwargs["max_output_tokens"] = max_output_tokens
    return types.GenerateContentConfig(**kwargs)


def rest_request(system_instruction: str, user_text: str, schema: dict, *,
                 thinking_level: str = "", temperature=None,
                 max_output_tokens: int = None) -> dict:
    """The same request as `sdk_config` + contents, in the REST JSON the Batch API takes."""
    generation = {"responseMimeType": "application/json", "responseSchema": schema}
    if thinking_level:
        generation["thinkingConfig"] = {"thinkingLevel": thinking_level.upper()}
    if temperature is not None:
        generation["temperature"] = temperature
    if max_output_tokens:
        generation["maxOutputTokens"] = max_output_tokens
    return {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"role": "user", "parts": [{"text": user_text}]}],
        "generationConfig": generation,
        "safetySettings": [{"category": c, "threshold": "OFF"} for c in _SAFETY_CATEGORIES],
    }


# --------------------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------------------- #
def sdk_usage(resp) -> dict:
    u = resp.usage_metadata
    return {
        "input": getattr(u, "prompt_token_count", 0) or 0,
        "output": getattr(u, "candidates_token_count", 0) or 0,
        "thinking": getattr(u, "thoughts_token_count", 0) or 0,
        "cached": getattr(u, "cached_content_token_count", 0) or 0,
    }


def _check_finish(block_reason, finish_reason) -> None:
    if block_reason:
        raise SafetyBlockedError(f"Prompt blocked before generation (block_reason={block_reason})")
    finish = str(finish_reason or "")
    if any(s in finish for s in ("SAFETY", "PROHIBITED_CONTENT", "RECITATION", "BLOCKLIST", "SPII")):
        raise SafetyBlockedError(f"Response blocked (finish_reason={finish})")
    if "MAX_TOKENS" in finish:
        raise MaxTokensError(f"Response truncated (finish_reason={finish})")


def _strip_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines)
    return s


def rest_usage(resp: dict) -> dict:
    u = resp.get("usageMetadata") or {}
    return {"input": u.get("promptTokenCount", 0), "output": u.get("candidatesTokenCount", 0),
            "thinking": u.get("thoughtsTokenCount", 0), "cached": u.get("cachedContentTokenCount", 0)}


def rest_response(resp: dict) -> tuple:
    """(text, usage) from one Batch API result; raises like utils.rate_limit.validate_response."""
    usage = rest_usage(resp)
    candidates = resp.get("candidates") or []
    _check_finish((resp.get("promptFeedback") or {}).get("blockReason"),
                  candidates[0].get("finishReason") if candidates else None)
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise SafetyBlockedError("Empty response text")
    return _strip_fence(text), usage


# --------------------------------------------------------------------------------------- #
# Batch API
# --------------------------------------------------------------------------------------- #
def _state_name(job) -> str:
    return getattr(job.state, "name", str(job.state))


def run_batch(client, model: str, requests: list, state_path: str, logger,
              display_name: str = "cfmm-diarization") -> dict:
    """Run [(key, rest_request), ...] as one Batch API job and wait for it.

    The job name is saved to `state_path` as soon as it is created, and the downloaded
    results next to it, so an interrupted run picks up the same job or results instead of
    paying again. That also holds when the interrupted run had already stored some of the
    results: the next run then asks for fewer keys, all of them part of the saved job, and
    gets the saved job's results (the keys it no longer asks for are ignored by the caller).
    Call `clear_batch(state_path)` once the results are safely stored. Returns
    {key: ("ok", text, usage) | ("blocked", message, usage) | ("error", message, usage)}.
    Keys missing from the result (e.g. the job failed) are simply absent.
    """
    results_path = state_path + ".results.jsonl"
    state = {}
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f)
    keys = [k for k, _ in requests]
    same_job = (bool(state.get("keys")) and set(keys) <= set(state["keys"])
                and state.get("model", model) == model)

    if same_job and os.path.exists(results_path):
        logger.info(f"Using batch results already downloaded to {results_path}")
        with open(results_path, encoding="utf-8") as f:
            return _parse_results(f.read())

    if state.get("job") and same_job:
        job = client.batches.get(name=state["job"])
        logger.info(f"Resuming batch job {job.name} ({_state_name(job)})")
    else:
        jsonl = state_path + ".requests.jsonl"
        with open(jsonl, "w", encoding="utf-8") as f:
            for key, req in requests:
                f.write(json.dumps({"key": key, "request": req}, ensure_ascii=False) + "\n")
        uploaded = client.files.upload(
            file=jsonl, config=types.UploadFileConfig(display_name=display_name, mime_type="jsonl"))
        job = client.batches.create(model=model, src=uploaded.name,
                                    config={"display_name": display_name})
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump({"job": job.name, "model": model, "keys": keys}, f)
        logger.info(f"Submitted batch job {job.name}: {len(requests)} request(s) on {model}")

    while _state_name(job) not in _DONE_STATES:
        time.sleep(BATCH_POLL_SECONDS)
        job = client.batches.get(name=job.name)
        logger.info(f"Batch job {job.name}: {_state_name(job)}")

    if _state_name(job) != "JOB_STATE_SUCCEEDED":
        logger.warning(f"Batch job {job.name} ended {_state_name(job)}: {getattr(job, 'error', '')}")
        clear_batch(state_path)          # let the next run resubmit
        return {}

    raw = client.files.download(file=job.dest.file_name).decode("utf-8")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write(raw)
    return _parse_results(raw)


def _parse_results(raw: str) -> dict:
    results = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        key = item.get("key")
        resp = item.get("response")
        if not resp:
            results[key] = ("error", json.dumps(item.get("error") or item.get("status")), {})
            continue
        try:
            text, usage = rest_response(resp)
            results[key] = ("ok", text, usage)
        except SafetyBlockedError as e:
            results[key] = ("blocked", str(e), rest_usage(resp))
        except MaxTokensError as e:
            results[key] = ("error", str(e), rest_usage(resp))
    return results


def clear_batch(state_path: str) -> None:
    """Forget a finished batch (job state, request file and downloaded results)."""
    for path in (state_path, state_path + ".requests.jsonl", state_path + ".results.jsonl"):
        if os.path.exists(path):
            os.remove(path)
