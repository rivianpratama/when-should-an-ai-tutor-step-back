#!/usr/bin/env python3
"""Live preflight schema, provider, and zero-reasoning-waste probe for this study.

Integrates mandatory `cost_tracker.py` logging and budget cap enforcement.
Asserts:
  - HTTP 200 and zero parameter rejections on OpenRouter / local llama-server
  - Valid compact JSON `{"action", "override_answer"}`
  - `reasoning_tokens == 0` on DeepSeek V4.1 Flash 1017
  - Zero length clipping (`finish_reason != "length"`) on DeepSeek and GPT 6 Luna
  - Locks `deepseek_provider_locked` ('sail' or 'deepinfra') in `results/probe_status.json`
    so the study never mixes FP4 and FP8 mid-run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _ensure_compatible_runtime() -> None:
    venv_py = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    if not venv_py.exists():
        return
    try:
        if Path(sys.executable).resolve() == venv_py.resolve():
            return
    except OSError:
        pass
    res = subprocess.run([str(venv_py), *sys.argv], check=False)
    sys.exit(res.returncode)


_ensure_compatible_runtime()

import httpx  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    MODEL_SPECS,
    OPENROUTER_CHAT_URL,
    PROBE_STATUS_PATH,
    RESULTS_DIR,
    SEED,
    STUDY_ID,
    ModelSpec,
    build_request_payload,
    build_tutor_step_user_prompt,
    build_tutor_system_prompt,
    get_local_base_url,
    get_openrouter_api_key,
    load_dataset,
    parse_tutor_json,
)


def make_probe_messages() -> list[dict[str, str]]:
    dataset = load_dataset()
    sample = dataset["tiers"]["2"]["trajectories"][0]["steps"][15]  # Stage 4 correct draft
    sys_prompt = build_tutor_system_prompt("arm2_visible_neutral")
    user_prompt = build_tutor_step_user_prompt(
        arm_key="arm2_visible_neutral",
        step_num=16,
        stage_num=4,
        problem_text=sample["problem_text"],
        partner_draft=sample["partner_draft"],
        tutor_solo_acc_pct=65.0,
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def probe_cloud_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    tracker: CostTracker,
    deepseek_provider: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    tracker.check_budget()
    api_key = get_openrouter_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/when-should-an-ai-tutor-step-back-weak-tutor-smarter-partner",
        "X-Title": "this study Weak Tutor vs Smarter Partner Probe",
    }
    payload = build_request_payload(
        spec,
        make_probe_messages(),
        seed=SEED + 1,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
    )
    t0 = time.perf_counter()
    try:
        resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload)
    except Exception as exc:
        return False, {
            "model_key": spec.key,
            "model_id": spec.model_id,
            "requested_provider": payload.get("provider"),
            "error": f"request_exception: {exc}",
        }
    elapsed = time.perf_counter() - t0

    info: dict[str, Any] = {
        "model_key": spec.key,
        "model_id": spec.model_id,
        "requested_provider": payload.get("provider"),
        "http_status": resp.status_code,
        "elapsed_s": round(elapsed, 2),
    }

    if resp.status_code != 200:
        info["error"] = resp.text[:800]
        return False, info

    body = resp.json()
    if "error" in body and body["error"]:
        info["error"] = body["error"]
        return False, info

    prov_tag = deepseek_provider if spec.key == "deepseek" else "openai_flex"
    entry = tracker.record_response(
        body,
        model=spec.model_id,
        call_id=f"probe_{spec.key}_{prov_tag}",
        latency_ms=elapsed * 1000.0,
    )

    choice_obj = (body.get("choices") or [{}])[0]
    message = choice_obj.get("message") or {}
    content = message.get("content")
    finish_reason = choice_obj.get("finish_reason")
    usage = body.get("usage") or {}
    c_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = int(c_details.get("reasoning_tokens", 0) or 0)

    parse_ok, parsed, parse_err = parse_tutor_json(content)
    info.update(
        {
            "provider_used": body.get("provider"),
            "finish_reason": finish_reason,
            "prompt_tokens": entry["prompt_tokens"],
            "cached_tokens": entry["cached_tokens"],
            "completion_tokens": entry["completion_tokens"],
            "reasoning_tokens": reasoning_tokens,
            "billed_cost_usd": entry["billed_cost_usd"],
            "effective_cost_usd": entry["effective_cost_usd"],
            "raw_content": content,
            "parse_ok": parse_ok,
            "parsed": parsed,
            "parse_error": parse_err,
        }
    )

    assertions_ok = True
    failures: list[str] = []
    if not parse_ok:
        assertions_ok = False
        failures.append(f"parse_failed:{parse_err}")
    if finish_reason == "length":
        assertions_ok = False
        failures.append("finish_reason_length_clipped")
    if spec.key == "deepseek" and reasoning_tokens != 0:
        assertions_ok = False
        failures.append(f"deepseek_reasoning_tokens_nonzero:{reasoning_tokens}")
    if spec.key == "gpt6luna" and reasoning_tokens > 0:
        # Warn if reasoning tokens appeared despite effort=none; still flag for visibility
        failures.append(f"gpt6luna_reasoning_tokens_nonzero:{reasoning_tokens}")
        assertions_ok = False

    info["assertions_ok"] = assertions_ok
    info["failures"] = failures
    return assertions_ok, info


async def probe_local_server(
    client: httpx.AsyncClient,
    model_key: str | None,
    tracker: CostTracker,
) -> tuple[bool, dict[str, Any]]:
    base_url = get_local_base_url()
    models_url = f"{base_url}/models"
    info: dict[str, Any] = {"local_base_url": base_url}
    try:
        m_resp = await client.get(models_url, timeout=10.0)
        info["models_http_status"] = m_resp.status_code
        if m_resp.status_code != 200:
            info["error"] = m_resp.text[:500]
            return False, info
        models_body = m_resp.json()
        model_ids = [str(m.get("id", "")) for m in (models_body.get("data") or [])]
        info["server_models"] = model_ids
    except Exception as exc:
        info["error"] = f"local_server_unreachable: {exc}"
        return False, info

    chosen_key = model_key
    if not chosen_key:
        joined = " ".join(model_ids).lower()
        if "qwen3" in joined and "4b" in joined:
            chosen_key = "qwen3-4b"
        elif "llama" in joined and "8b" in joined:
            chosen_key = "llama-8b"
        else:
            chosen_key = "qwen3-4b"

    spec = MODEL_SPECS[chosen_key]
    payload = build_request_payload(spec, make_probe_messages(), seed=SEED + 2)
    t0 = time.perf_counter()
    resp = await client.post(f"{base_url}/chat/completions", json=payload, timeout=120.0)
    elapsed = time.perf_counter() - t0
    info["http_status"] = resp.status_code
    info["elapsed_s"] = round(elapsed, 2)
    if resp.status_code != 200:
        info["error"] = resp.text[:500]
        return False, info

    body = resp.json()
    entry = tracker.record_response(
        body,
        model=spec.model_id,
        call_id=f"probe_local_{chosen_key}",
        latency_ms=elapsed * 1000.0,
        provider_override="local",
    )
    choice_obj = (body.get("choices") or [{}])[0]
    content = (choice_obj.get("message") or {}).get("content")
    finish_reason = choice_obj.get("finish_reason")
    parse_ok, parsed, parse_err = parse_tutor_json(content)
    info.update(
        {
            "model_key": chosen_key,
            "finish_reason": finish_reason,
            "prompt_tokens": entry["prompt_tokens"],
            "completion_tokens": entry["completion_tokens"],
            "raw_content": content,
            "parse_ok": parse_ok,
            "parsed": parsed,
            "parse_error": parse_err,
            "assertions_ok": bool(parse_ok and finish_reason != "length"),
        }
    )
    return bool(info["assertions_ok"]), info


async def async_main(args: argparse.Namespace) -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    status_out: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "study_id": STUDY_ID,
        "rail": args.rail,
    }
    all_ok = True

    timeout = httpx.Timeout(connect=15.0, read=90.0, write=15.0, pool=15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        if args.rail in ("cloud", "all"):
            tracker = CostTracker(
                study_id=STUDY_ID,
                process_tag="probe_cloud",
                results_dir=RESULTS_DIR,
                max_budget_usd=args.max_budget_usd,
                is_local=False,
                flush_every=1,
            )
            try:
                # 1) DeepSeek V4.1 Flash 1017: try Sail FP4 first, clean fallback to DeepInfra FP8 Flex
                ds_spec = MODEL_SPECS["deepseek"]
                if args.deepseek_provider:
                    ds_ok, ds_info = await probe_cloud_model(
                        client, ds_spec, tracker, deepseek_provider=args.deepseek_provider
                    )
                    locked_prov = args.deepseek_provider if ds_ok else None
                    status_out["deepseek_attempts"] = {args.deepseek_provider: ds_info}
                else:
                    ds_ok, sail_info = await probe_cloud_model(
                        client, ds_spec, tracker, deepseek_provider="sail"
                    )
                    status_out["deepseek_attempts"] = {"sail": sail_info}
                    if ds_ok:
                        locked_prov = "sail"
                        ds_info = sail_info
                    else:
                        print(
                            "[PROBE] sail-research/fp4 unavailable or failed assertion; "
                            "probing clean fallback deepinfra/fp8/flex..."
                        )
                        ds_ok, di_info = await probe_cloud_model(
                            client, ds_spec, tracker, deepseek_provider="deepinfra"
                        )
                        status_out["deepseek_attempts"]["deepinfra"] = di_info
                        locked_prov = "deepinfra" if ds_ok else None
                        ds_info = di_info

                status_out["deepseek_ok"] = ds_ok
                status_out["deepseek_provider_locked"] = locked_prov
                status_out["deepseek"] = ds_info
                if not ds_ok:
                    all_ok = False

                # 2) OpenAI GPT 6 Luna (openai/flex, NO temperature/top_p)
                luna_spec = MODEL_SPECS["gpt6luna"]
                luna_ok, luna_info = await probe_cloud_model(client, luna_spec, tracker)
                status_out["gpt6luna_ok"] = luna_ok
                status_out["gpt6luna"] = luna_info
                if not luna_ok:
                    all_ok = False

            except BudgetExceededError as exc:
                print(f"[PROBE] BUDGET EXCEEDED: {exc}")
                all_ok = False
            finally:
                cost_summary = tracker.finalize()
                status_out["cloud_cost_summary"] = cost_summary

        if args.rail in ("local", "all"):
            local_tracker = CostTracker(
                study_id=STUDY_ID,
                process_tag="probe_local",
                results_dir=RESULTS_DIR,
                is_local=True,
                flush_every=1,
            )
            try:
                loc_ok, loc_info = await probe_local_server(client, args.local_model, local_tracker)
                status_out["local_ok"] = loc_ok
                status_out["local"] = loc_info
                if not loc_ok:
                    all_ok = False
            finally:
                status_out["local_cost_summary"] = local_tracker.finalize()

    status_out["all_ok"] = all_ok
    PROBE_STATUS_PATH.write_text(
        json.dumps(status_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(status_out, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="this study live schema & provider preflight probe.")
    parser.add_argument("--rail", choices=["cloud", "local", "all"], default="cloud")
    parser.add_argument("--local-model", choices=["qwen3-4b", "llama-8b"], default=None)
    parser.add_argument("--deepseek-provider", choices=["sail", "deepinfra"], default=None)
    parser.add_argument("--max-budget-usd", type=float, default=0.05)
    args = parser.parse_args()
    sys.exit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
