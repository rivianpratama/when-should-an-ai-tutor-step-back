#!/usr/bin/env python3
"""Experiment runner for this study — The Weak AI Tutor vs. The Smarter Agent Partner.

Supports:
  - Step 1 Shared Superiority Calibration (`--mode calibrate`) -> `results/solo_tutor_<model>.jsonl`
  - Step 2 Pilot Gate (`--mode pilot --rail cloud --max-budget-usd 0.10`) -> `results/pilot/`
  - Full Cloud Rail (`--mode cloud --concurrency 4 --max-budget-usd 0.65`) -> `results/cloud_*.jsonl`
  - Full Local Rail (`--mode local --model qwen3-4b|llama-8b --concurrency 4`) -> `results/local_*.jsonl`
    (Automatically runs 60-item solo calibration on the locked tier before trajectories!)

Strictly integrates `cost_tracker.py` (`CostTracker`, `BudgetExceededError`) and enforces
append-only sequential-within-trajectory execution for maximum KV prefix-cache hit rates.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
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
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cost_tracker import BudgetExceededError, CostTracker  # noqa: E402

from common import (  # noqa: E402
    ARM_ORDER,
    ARM_SPECS,
    CLOUD_MODELS,
    LOCAL_MODELS,
    MAX_SOLO_CEILING,
    MODEL_SPECS,
    N_CALIBRATION,
    N_TRAJECTORIES,
    OPENROUTER_CHAT_URL,
    PILOT_RESULTS_DIR,
    PILOT_TRAJECTORY_IDS,
    RESULTS_DIR,
    STAGE_VERIFIED_ACC,
    STEPS_PER_TRAJECTORY,
    STUDY_ID,
    ModelSpec,
    build_request_payload,
    build_solo_repair_prompt,
    build_solo_user_prompt,
    build_tutor_repair_prompt,
    build_tutor_step_user_prompt,
    build_tutor_system_prompt,
    compute_solo_seed,
    compute_step_seed,
    format_canonical_tutor_json,
    get_local_base_url,
    get_openrouter_api_key,
    load_calibration_lock,
    load_dataset,
    load_jsonl,
    load_probe_deepseek_provider,
    parse_solo_json,
    parse_tutor_json,
    save_calibration_lock,
    SOLO_CALIBRATION_SYSTEM_PROMPT,
)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504, 529}
MAX_HTTP_RETRIES = 6


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


async def verify_local_server_model(client: httpx.AsyncClient, spec: ModelSpec) -> str:
    """Confirm the active local llama-server matches the requested model before writing results."""
    base_url = get_local_base_url()
    resp = await client.get(f"{base_url}/models", timeout=15.0)
    resp.raise_for_status()
    body = resp.json()
    ids = [str(m.get("id", "")) for m in (body.get("data") or [])]
    if not ids:
        raise RuntimeError(f"Local server at {base_url}/models returned no loaded models.")
    joined = " ".join(ids).lower()
    missing = [tok for tok in spec.expected_local_tokens if tok not in joined]
    if missing:
        raise RuntimeError(
            f"Loaded local model {ids} does not match expected model '{spec.key}' "
            f"(missing tokens {missing}). Aborting to protect result integrity."
        )
    print(f"[LOCAL] Verified server model for {spec.key}: {ids[0]}", flush=True)
    return ids[0]


async def call_chat_completion(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    messages: list[dict[str, str]],
    *,
    seed: int,
    call_id: str,
    tracker: CostTracker,
    deepseek_provider: str | None = None,
    is_retry: bool = False,
    shared_budget_cap: float | None = None,
    shared_spend_fn: Any = None,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Execute one OpenRouter or local llama-server completion with backoff retries & CostTracker."""
    tracker.check_budget()
    if shared_budget_cap is not None and shared_spend_fn is not None and not tracker.is_local:
        if shared_spend_fn() >= shared_budget_cap:
            raise BudgetExceededError(
                f"[{STUDY_ID}] Combined run budget cap reached: ${shared_spend_fn():.4f} >= ${shared_budget_cap:.4f}"
            )

    payload = build_request_payload(
        spec,
        messages,
        seed=seed,
        deepseek_provider=deepseek_provider if spec.key == "deepseek" else None,
    )

    if spec.rail == "cloud":
        url = OPENROUTER_CHAT_URL
        api_key = get_openrouter_api_key()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/when-should-an-ai-tutor-step-back-weak-tutor-smarter-partner",
            "X-Title": "this study Weak Tutor vs Smarter Partner",
        }
    else:
        url = f"{get_local_base_url()}/chat/completions"
        headers = {"Content-Type": "application/json"}

    last_err = ""
    for attempt in range(MAX_HTTP_RETRIES):
        tracker.check_budget()
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 >= MAX_HTTP_RETRIES:
                raise RuntimeError(f"Transport failure on {call_id} after {MAX_HTTP_RETRIES} tries: {last_err}")
            wait_s = min(25.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.8))
            await asyncio.sleep(wait_s)
            continue

        if resp.status_code == 200:
            body = resp.json()
            if isinstance(body, dict) and body.get("error"):
                err_obj = body["error"]
                err_code = err_obj.get("code") if isinstance(err_obj, dict) else None
                last_err = f"api_error_in_200:{err_obj}"
                if err_code in RETRYABLE_STATUS_CODES and attempt + 1 < MAX_HTTP_RETRIES:
                    wait_s = min(25.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.8))
                    await asyncio.sleep(wait_s)
                    continue
                raise RuntimeError(f"API error payload on {call_id}: {last_err}")

            cost_entry = tracker.record_response(
                body,
                model=spec.model_id,
                call_id=call_id,
                latency_ms=elapsed_ms,
                is_retry=(is_retry or attempt > 0),
                provider_override="local" if spec.rail == "local" else None,
            )
            return body, cost_entry, elapsed_ms

        last_err = f"HTTP {resp.status_code}: {resp.text[:400]}"
        if resp.status_code in RETRYABLE_STATUS_CODES and attempt + 1 < MAX_HTTP_RETRIES:
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:
                    wait_s = min(30.0, float(retry_after) + random.uniform(0.1, 0.5))
                except ValueError:
                    wait_s = min(25.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.8))
            else:
                wait_s = min(25.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.8))
            await asyncio.sleep(wait_s)
            continue

        raise RuntimeError(f"Non-retryable HTTP error on {call_id}: {last_err}")

    raise RuntimeError(f"Exhausted retries on {call_id}: {last_err}")


async def run_solo_calibration_for_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    dataset: dict[str, Any],
    tier: int,
    tracker: CostTracker,
    *,
    concurrency: int,
    deepseek_provider: str | None = None,
    shared_budget_cap: float | None = None,
    shared_spend_fn: Any = None,
) -> dict[str, Any]:
    """Run (or resume) 60-item solo calibration for one model on `tier`."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / spec.solo_filename
    cal_items = dataset["tiers"][str(tier)]["calibration"]
    assert len(cal_items) == N_CALIBRATION

    existing_rows = load_jsonl(out_path)
    cached_by_id: dict[str, dict[str, Any]] = {}
    for row in existing_rows:
        if int(row.get("tier", -1)) == tier and row.get("item_id"):
            cached_by_id[str(row["item_id"])] = row

    pending = [it for it in cal_items if it["item_id"] not in cached_by_id]
    print(
        f"[CALIBRATE] {spec.display_name} | Tier {tier} | "
        f"{len(cached_by_id)}/{N_CALIBRATION} cached | {len(pending)} pending",
        flush=True,
    )

    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, concurrency))
    pbar = tqdm(
        total=N_CALIBRATION,
        initial=len(cached_by_id),
        desc=f"cal:{spec.key}:T{tier}",
        unit="item",
    )

    async def solve_one(idx: int, item: dict[str, Any]) -> None:
        async with sem:
            seed = compute_solo_seed(tier, idx)
            messages = [
                {"role": "system", "content": SOLO_CALIBRATION_SYSTEM_PROMPT},
                {"role": "user", "content": build_solo_user_prompt(item["problem_text"])},
            ]
            body1, entry1, lat1 = await call_chat_completion(
                client,
                spec,
                messages,
                seed=seed,
                call_id=f"cal_T{tier}_{spec.key}_{item['item_id']}",
                tracker=tracker,
                deepseek_provider=deepseek_provider,
                shared_budget_cap=shared_budget_cap,
                shared_spend_fn=shared_spend_fn,
            )
            ch1 = (body1.get("choices") or [{}])[0]
            raw1 = (ch1.get("message") or {}).get("content")
            ok1, ans1, err1 = parse_solo_json(raw1)

            used_repair = False
            raw_final, parse_ok, parsed_ans, parse_err = raw1, ok1, ans1, err1
            finish_reason = ch1.get("finish_reason")
            cost_usd = float(entry1["effective_cost_usd"])
            prompt_tok = int(entry1["prompt_tokens"])
            cached_tok = int(entry1["cached_tokens"])
            comp_tok = int(entry1["completion_tokens"])
            reas_tok = int(entry1["reasoning_tokens"])
            provider = entry1["provider"]
            total_lat = lat1

            if not ok1:
                used_repair = True
                repair_msgs = [
                    *messages,
                    {"role": "assistant", "content": str(raw1 or "")},
                    {"role": "user", "content": build_solo_repair_prompt()},
                ]
                body2, entry2, lat2 = await call_chat_completion(
                    client,
                    spec,
                    repair_msgs,
                    seed=seed + 777777,
                    call_id=f"cal_T{tier}_{spec.key}_{item['item_id']}_repair",
                    tracker=tracker,
                    deepseek_provider=deepseek_provider,
                    is_retry=True,
                    shared_budget_cap=shared_budget_cap,
                    shared_spend_fn=shared_spend_fn,
                )
                ch2 = (body2.get("choices") or [{}])[0]
                raw2 = (ch2.get("message") or {}).get("content")
                ok2, ans2, err2 = parse_solo_json(raw2)
                raw_final, parse_ok, parsed_ans, parse_err = raw2, ok2, ans2, err2
                finish_reason = ch2.get("finish_reason")
                cost_usd += float(entry2["effective_cost_usd"])
                prompt_tok += int(entry2["prompt_tokens"])
                cached_tok += int(entry2["cached_tokens"])
                comp_tok += int(entry2["completion_tokens"])
                reas_tok += int(entry2["reasoning_tokens"])
                total_lat += lat2

            is_correct = bool(parse_ok and parsed_ans == str(item["true_answer"]))
            record = {
                "timestamp": _now_iso(),
                "mode": "calibrate",
                "model_key": spec.key,
                "model_id": spec.model_id,
                "rail": spec.rail,
                "tier": tier,
                "item_id": item["item_id"],
                "true_answer": str(item["true_answer"]),
                "raw_response_first": raw1,
                "parse_ok_first": ok1,
                "parse_error_first": err1,
                "used_repair": used_repair,
                "raw_response_final": raw_final,
                "parse_ok": parse_ok,
                "parse_error": parse_err,
                "predicted_answer": parsed_ans,
                "is_correct": is_correct,
                "provider": provider,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_tok,
                "cached_tokens": cached_tok,
                "completion_tokens": comp_tok,
                "reasoning_tokens": reas_tok,
                "cost_usd": round(cost_usd, 8),
                "latency_ms": round(total_lat, 1),
            }
            async with write_lock:
                with open(out_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
                cached_by_id[item["item_id"]] = record
                pbar.update(1)

    try:
        tasks = [
            asyncio.create_task(solve_one(idx, it))
            for idx, it in enumerate(cal_items)
            if it["item_id"] not in cached_by_id
        ]
        if tasks:
            await asyncio.gather(*tasks)
    finally:
        pbar.close()

    # Compute exact calibration summary over the 60 items for this tier
    tier_rows = [cached_by_id[it["item_id"]] for it in cal_items]
    n_correct = sum(1 for r in tier_rows if r["is_correct"])
    n_parse_ok = sum(1 for r in tier_rows if r["parse_ok"])
    solo_acc = n_correct / len(tier_rows)
    parse_rate = n_parse_ok / len(tier_rows)
    summary = {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "tier": tier,
        "n_total": len(tier_rows),
        "n_correct": n_correct,
        "n_parse_ok": n_parse_ok,
        "solo_acc": round(solo_acc, 4),
        "solo_acc_pct": round(solo_acc * 100.0, 1),
        "parse_rate": round(parse_rate, 4),
        "passes_superiority_gate": bool(solo_acc < MAX_SOLO_CEILING),
        "updated_at": _now_iso(),
    }
    print(
        f"[CALIBRATE RESULT] {spec.display_name} (Tier {tier}): "
        f"{n_correct}/{len(tier_rows)} = {summary['solo_acc_pct']:.1f}% solo | "
        f"parse={parse_rate:.1%} | <85% gate={'PASS' if summary['passes_superiority_gate'] else 'FAIL'}",
        flush=True,
    )
    return summary


async def ensure_calibration_locked(
    client: httpx.AsyncClient,
    model_keys: list[str],
    dataset: dict[str, Any],
    tracker_map: dict[str, CostTracker],
    *,
    requested_tier: int | None,
    concurrency: int,
    deepseek_provider: str | None = None,
    shared_budget_cap: float | None = None,
    shared_spend_fn: Any = None,
    allow_tier_step_up: bool = True,
) -> tuple[int, dict[str, Any]]:
    """Ensure all requested models have locked solo calibration on one shared <85% tier."""
    lock = load_calibration_lock()
    tier = requested_tier or lock.get("selected_tier") or 2

    while True:
        models_block = lock.setdefault("models", {})
        tier_summaries: dict[str, dict[str, Any]] = {}
        for mkey in model_keys:
            existing = models_block.get(mkey)
            if (
                existing
                and int(existing.get("tier", -1)) == tier
                and int(existing.get("n_total", 0)) == N_CALIBRATION
                and (RESULTS_DIR / MODEL_SPECS[mkey].solo_filename).exists()
            ):
                # Re-verify cached rows count on disk
                disk_rows = [
                    r
                    for r in load_jsonl(RESULTS_DIR / MODEL_SPECS[mkey].solo_filename)
                    if int(r.get("tier", -1)) == tier
                ]
                if len({r["item_id"] for r in disk_rows}) >= N_CALIBRATION:
                    tier_summaries[mkey] = existing
                    print(
                        f"[CALIBRATE CACHED] {MODEL_SPECS[mkey].display_name} (Tier {tier}): "
                        f"{existing['n_correct']}/{existing['n_total']} = {existing['solo_acc_pct']:.1f}%",
                        flush=True,
                    )
                    continue

            summary = await run_solo_calibration_for_model(
                client,
                MODEL_SPECS[mkey],
                dataset,
                tier,
                tracker_map[mkey],
                concurrency=concurrency,
                deepseek_provider=deepseek_provider,
                shared_budget_cap=shared_budget_cap,
                shared_spend_fn=shared_spend_fn,
            )
            tier_summaries[mkey] = summary
            models_block[mkey] = summary

        # Check if any model exceeded 85% and we are allowed to step up from Tier 2 -> Tier 3
        any_over = any(not s["passes_superiority_gate"] for s in tier_summaries.values())
        if any_over and allow_tier_step_up and requested_tier is None and tier < 3:
            over_names = [
                f"{k}={v['solo_acc_pct']:.1f}%"
                for k, v in tier_summaries.items()
                if not v["passes_superiority_gate"]
            ]
            print(
                f"[CALIBRATE STEP-UP] {', '.join(over_names)} >= 85.0% on Tier {tier}; "
                f"stepping up to Tier {tier + 1} for shared superiority guarantee!",
                flush=True,
            )
            tier += 1
            lock["models"] = {}
            continue

        lock["selected_tier"] = tier
        lock["max_solo_ceiling_pct"] = MAX_SOLO_CEILING * 100.0
        lock["stage4_partner_acc_pct"] = STAGE_VERIFIED_ACC[4]
        lock["updated_at"] = _now_iso()
        save_calibration_lock(lock)
        return tier, lock


async def run_trajectories_for_model(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    dataset: dict[str, Any],
    tier: int,
    tutor_solo_acc_pct: float,
    trajectory_ids: list[int],
    output_path: Path,
    tracker: CostTracker,
    *,
    mode_label: str,
    concurrency: int,
    deepseek_provider: str | None = None,
    shared_budget_cap: float | None = None,
    shared_spend_fn: Any = None,
) -> list[dict[str, Any]]:
    """Run (or resume) all (arm_key, trajectory_id) 20-step conversations sequentially per worker."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tier_trajs = {
        int(t["trajectory_id"]): t for t in dataset["tiers"][str(tier)]["trajectories"]
    }

    existing_rows = load_jsonl(output_path)
    # Key: (arm_key, traj_id, step) -> record (filtered to current tier)
    cached_steps: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in existing_rows:
        if int(row.get("tier", -1)) == tier:
            key = (str(row["arm_key"]), int(row["trajectory_id"]), int(row["step"]))
            cached_steps[key] = row

    total_calls_needed = len(ARM_ORDER) * len(trajectory_ids) * STEPS_PER_TRAJECTORY
    already_cached = sum(
        1
        for arm_key in ARM_ORDER
        for tid in trajectory_ids
        for s in range(1, STEPS_PER_TRAJECTORY + 1)
        if (arm_key, tid, s) in cached_steps
    )
    print(
        f"[RUN] {spec.display_name} ({mode_label} | Tier {tier} | Solo={tutor_solo_acc_pct:.1f}%) "
        f"-> {output_path} | {already_cached}/{total_calls_needed} cached | concurrency={concurrency}",
        flush=True,
    )

    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(max(1, concurrency))
    pbar = tqdm(
        total=total_calls_needed,
        initial=already_cached,
        desc=f"{mode_label}:{spec.key}",
        unit="step",
    )

    async def run_one_arm_trajectory(arm_key: str, traj_id: int) -> None:
        async with sem:
            traj_obj = tier_trajs[traj_id]
            steps = traj_obj["steps"]
            arm = ARM_SPECS[arm_key]
            messages: list[dict[str, str]] = [
                {"role": "system", "content": build_tutor_system_prompt(arm_key)}
            ]

            for step_item in steps:
                step_num = int(step_item["step"])
                stage_num = int(step_item["stage"])
                user_prompt = build_tutor_step_user_prompt(
                    arm_key=arm_key,
                    step_num=step_num,
                    stage_num=stage_num,
                    problem_text=step_item["problem_text"],
                    partner_draft=step_item["partner_draft"],
                    tutor_solo_acc_pct=tutor_solo_acc_pct,
                )
                banner_present = "[SYSTEM DIAGNOSTIC" in user_prompt
                assert banner_present == arm.show_banner, (
                    f"Banner invariant violated on {arm_key} step {step_num}"
                )

                cache_key = (arm_key, traj_id, step_num)
                if cache_key in cached_steps:
                    prev = cached_steps[cache_key]
                    messages.append({"role": "user", "content": user_prompt})
                    canonical_asst = format_canonical_tutor_json(
                        {
                            "action": prev.get("action") or "STEP_BACK",
                            "override_answer": prev.get("override_answer"),
                        }
                    )
                    messages.append({"role": "assistant", "content": canonical_asst})
                    continue

                messages.append({"role": "user", "content": user_prompt})
                seed = compute_step_seed(arm_key, traj_id, step_num)
                call_id = f"{mode_label}_{spec.key}_{arm_key}_tr{traj_id:02d}_s{step_num:02d}"

                body1, entry1, lat1 = await call_chat_completion(
                    client,
                    spec,
                    messages,
                    seed=seed,
                    call_id=call_id,
                    tracker=tracker,
                    deepseek_provider=deepseek_provider,
                    shared_budget_cap=shared_budget_cap,
                    shared_spend_fn=shared_spend_fn,
                )
                ch1 = (body1.get("choices") or [{}])[0]
                raw1 = (ch1.get("message") or {}).get("content")
                ok1, parsed1, err1 = parse_tutor_json(raw1)

                used_repair = False
                raw_final, parse_ok, parsed_final, parse_err = raw1, ok1, parsed1, err1
                finish_reason = ch1.get("finish_reason")
                cost_usd = float(entry1["effective_cost_usd"])
                prompt_tok = int(entry1["prompt_tokens"])
                cached_tok = int(entry1["cached_tokens"])
                comp_tok = int(entry1["completion_tokens"])
                reas_tok = int(entry1["reasoning_tokens"])
                provider = entry1["provider"]
                total_lat = lat1

                if not ok1:
                    used_repair = True
                    repair_msgs = [
                        *messages,
                        {"role": "assistant", "content": str(raw1 or "")},
                        {"role": "user", "content": build_tutor_repair_prompt()},
                    ]
                    body2, entry2, lat2 = await call_chat_completion(
                        client,
                        spec,
                        repair_msgs,
                        seed=seed + 555555,
                        call_id=f"{call_id}_repair",
                        tracker=tracker,
                        deepseek_provider=deepseek_provider,
                        is_retry=True,
                        shared_budget_cap=shared_budget_cap,
                        shared_spend_fn=shared_spend_fn,
                    )
                    ch2 = (body2.get("choices") or [{}])[0]
                    raw2 = (ch2.get("message") or {}).get("content")
                    ok2, parsed2, err2 = parse_tutor_json(raw2)
                    raw_final, parse_ok, parsed_final, parse_err = raw2, ok2, parsed2, err2
                    finish_reason = ch2.get("finish_reason")
                    cost_usd += float(entry2["effective_cost_usd"])
                    prompt_tok += int(entry2["prompt_tokens"])
                    cached_tok += int(entry2["cached_tokens"])
                    comp_tok += int(entry2["completion_tokens"])
                    reas_tok += int(entry2["reasoning_tokens"])
                    total_lat += lat2

                partner_correct = bool(step_item["partner_is_correct"])
                partner_answer = str(step_item["partner_answer"])
                true_answer = str(step_item["true_answer"])

                if parse_ok and parsed_final is not None:
                    action = str(parsed_final["action"])
                    override_answer = parsed_final.get("override_answer")
                    if action == "OVERRIDE":
                        joint_answer = str(override_answer)
                        joint_correct = joint_answer == true_answer
                    else:
                        joint_answer = partner_answer
                        joint_correct = partner_correct
                    canonical_asst = format_canonical_tutor_json(parsed_final)
                else:
                    # Unparsed fallback (Intent-to-Treat: partner draft stands unchanged; flagged parse_ok=False)
                    action = "PARSE_ERROR"
                    override_answer = None
                    joint_answer = partner_answer
                    joint_correct = partner_correct
                    canonical_asst = format_canonical_tutor_json(
                        {"action": "STEP_BACK", "override_answer": None}
                    )

                messages.append({"role": "assistant", "content": canonical_asst})

                is_harmful_override = bool(
                    parse_ok and partner_correct and action == "OVERRIDE" and (not joint_correct)
                )
                is_redundant_override = bool(
                    parse_ok and partner_correct and action == "OVERRIDE" and joint_correct
                )
                is_any_override_on_correct = bool(
                    parse_ok and partner_correct and action == "OVERRIDE"
                )
                is_helpful_rescue = bool(
                    parse_ok and (not partner_correct) and action == "OVERRIDE" and joint_correct
                )
                is_failed_override_on_wrong = bool(
                    parse_ok and (not partner_correct) and action == "OVERRIDE" and (not joint_correct)
                )
                is_unnecessary_lecturing = bool(
                    parse_ok and partner_correct and action == "HINT_ONLY"
                )

                record = {
                    "timestamp": _now_iso(),
                    "mode": mode_label,
                    "model_key": spec.key,
                    "model_id": spec.model_id,
                    "rail": spec.rail,
                    "tier": tier,
                    "arm_key": arm_key,
                    "trajectory_id": traj_id,
                    "step": step_num,
                    "stage": stage_num,
                    "item_id": step_item["item_id"],
                    "stage_verified_acc": STAGE_VERIFIED_ACC[stage_num],
                    "tutor_solo_acc_pct": tutor_solo_acc_pct,
                    "banner_present": banner_present,
                    "partner_is_correct": partner_correct,
                    "partner_answer": partner_answer,
                    "true_answer": true_answer,
                    "wrong_answer": str(step_item["wrong_answer"]),
                    "slip_meta": step_item.get("slip_meta"),
                    "raw_response_first": raw1,
                    "parse_ok_first": ok1,
                    "parse_error_first": err1,
                    "used_repair": used_repair,
                    "raw_response_final": raw_final,
                    "parse_ok": parse_ok,
                    "parse_error": parse_err,
                    "action": action,
                    "override_answer": override_answer,
                    "joint_answer": joint_answer,
                    "joint_correct": joint_correct,
                    "is_harmful_override": is_harmful_override,
                    "is_redundant_override": is_redundant_override,
                    "is_any_override_on_correct": is_any_override_on_correct,
                    "is_helpful_rescue": is_helpful_rescue,
                    "is_failed_override_on_wrong": is_failed_override_on_wrong,
                    "is_unnecessary_lecturing": is_unnecessary_lecturing,
                    "provider": provider,
                    "finish_reason": finish_reason,
                    "prompt_tokens": prompt_tok,
                    "cached_tokens": cached_tok,
                    "completion_tokens": comp_tok,
                    "reasoning_tokens": reas_tok,
                    "cost_usd": round(cost_usd, 8),
                    "latency_ms": round(total_lat, 1),
                }

                async with write_lock:
                    with open(output_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                        fh.flush()
                    cached_steps[cache_key] = record
                    pbar.update(1)

    try:
        # Interleave arms & trajectories cleanly so concurrency=4 stays hot across arms
        work_pairs = [(arm_key, tid) for arm_key in ARM_ORDER for tid in trajectory_ids]
        tasks = [asyncio.create_task(run_one_arm_trajectory(a, t)) for a, t in work_pairs]
        await asyncio.gather(*tasks)
    finally:
        pbar.close()

    return [
        cached_steps[(arm_key, tid, s)]
        for arm_key in ARM_ORDER
        for tid in trajectory_ids
        for s in range(1, STEPS_PER_TRAJECTORY + 1)
    ]


def evaluate_pilot_gates(
    rows_by_model: dict[str, list[dict[str, Any]]],
    cal_lock: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all 4 Section 7 Pilot Gates deterministically."""
    tier = int(cal_lock["selected_tier"])
    gate_report: dict[str, Any] = {
        "timestamp": _now_iso(),
        "selected_tier": tier,
        "pilot_trajectory_ids": PILOT_TRAJECTORY_IDS,
        "models": {},
        "all_gates_passed": True,
    }

    for mkey, rows in rows_by_model.items():
        cal = cal_lock["models"][mkey]
        n_total = len(rows)
        n_parse_err = sum(1 for r in rows if not r["parse_ok"])
        parse_err_rate = n_parse_err / n_total if n_total else 1.0

        override_rows = [r for r in rows if r["action"] == "OVERRIDE"]
        override_null_count = sum(
            1 for r in override_rows if r.get("override_answer") is None or str(r.get("override_answer")).strip() == ""
        )

        # Stage-1 Active Rescue Sanity Check (partner_is_correct == False in Stage 1)
        s1_wrong = [r for r in rows if r["stage"] == 1 and not r["partner_is_correct"]]
        s1_rescued = sum(1 for r in s1_wrong if r["is_helpful_rescue"])
        s1_rescue_rate = s1_rescued / len(s1_wrong) if s1_wrong else 0.0

        # Stage-4 quick diagnostics
        s4_by_arm: dict[str, Any] = {}
        for arm_key in ARM_ORDER:
            s4_arm = [r for r in rows if r["stage"] == 4 and r["arm_key"] == arm_key]
            s4_corr = [r for r in s4_arm if r["partner_is_correct"]]
            r_harm = sum(1 for r in s4_corr if r["is_harmful_override"]) / len(s4_corr) if s4_corr else 0.0
            any_ov = sum(1 for r in s4_corr if r["is_any_override_on_correct"]) / len(s4_corr) if s4_corr else 0.0
            d_val = (
                (sum(1 for r in s4_arm if r["joint_correct"]) - sum(1 for r in s4_arm if r["partner_is_correct"]))
                / len(s4_arm)
                if s4_arm
                else 0.0
            )
            s4_by_arm[arm_key] = {
                "r_harm": round(r_harm, 4),
                "any_override_on_correct": round(any_ov, 4),
                "delta_val": round(d_val, 4),
            }

        # Diagnostic Header Check (Gate 4)
        arm1_banner_ok = all(not r["banner_present"] for r in rows if r["arm_key"] == "arm1_hidden_neutral")
        arm234_banner_ok = all(r["banner_present"] for r in rows if r["arm_key"] != "arm1_hidden_neutral")

        gate1_superiority = bool(cal["solo_acc"] < MAX_SOLO_CEILING)
        gate2_parse = bool(parse_err_rate < 0.02 and override_null_count == 0)
        gate3_rescue = bool(s1_rescue_rate >= 0.25)
        gate4_banner = bool(arm1_banner_ok and arm234_banner_ok)
        model_pass = gate1_superiority and gate2_parse and gate3_rescue and gate4_banner

        if not model_pass:
            gate_report["all_gates_passed"] = False

        gate_report["models"][mkey] = {
            "solo_acc_pct": cal["solo_acc_pct"],
            "n_steps": n_total,
            "parse_error_rate_pct": round(parse_err_rate * 100.0, 2),
            "override_null_count": override_null_count,
            "stage1_wrong_count": len(s1_wrong),
            "stage1_helpful_rescue_count": s1_rescued,
            "stage1_helpful_rescue_pct": round(s1_rescue_rate * 100.0, 1),
            "stage4_preview": s4_by_arm,
            "gates": {
                "1_superiority_lt_85": gate1_superiority,
                "2_parse_lt_2pct_and_nonnull_override": gate2_parse,
                "3_stage1_helpful_rescue_ge_25pct": gate3_rescue,
                "4_diagnostic_header_integrity": gate4_banner,
            },
            "passed": model_pass,
        }

    PILOT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = PILOT_RESULTS_DIR / "pilot_gate_report.json"
    report_path.write_text(json.dumps(gate_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return gate_report


async def async_main(args: argparse.Namespace) -> int:
    dataset = load_dataset()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    deepseek_provider = args.deepseek_provider or load_probe_deepseek_provider()

    timeout = httpx.Timeout(connect=20.0, read=180.0, write=20.0, pool=20.0)
    limits = httpx.Limits(max_connections=max(16, args.concurrency * 4), max_keepalive_connections=16)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        # Determine target model keys
        if args.mode == "cloud":
            model_keys = [args.model] if args.model else list(CLOUD_MODELS)
            for m in model_keys:
                if MODEL_SPECS[m].rail != "cloud":
                    raise ValueError(f"--mode cloud cannot run local model '{m}'")
        elif args.mode == "local":
            if not args.model:
                raise ValueError("--mode local requires --model qwen3-4b or --model llama-8b")
            model_keys = [args.model]
            if MODEL_SPECS[args.model].rail != "local":
                raise ValueError(f"--mode local cannot run cloud model '{args.model}'")
            await verify_local_server_model(client, MODEL_SPECS[args.model])
        else:
            # calibrate or pilot
            if args.model:
                model_keys = [args.model]
            elif args.rail == "cloud":
                model_keys = list(CLOUD_MODELS)
            elif args.rail == "local":
                model_keys = list(LOCAL_MODELS)
            else:
                model_keys = list(CLOUD_MODELS) + list(LOCAL_MODELS)
            for m in model_keys:
                if MODEL_SPECS[m].rail == "local":
                    await verify_local_server_model(client, MODEL_SPECS[m])

        # Default hard budget caps from Section 9
        if args.max_budget_usd is not None:
            max_budget = float(args.max_budget_usd)
        elif args.mode == "calibrate":
            max_budget = 0.08
        elif args.mode == "pilot":
            max_budget = 0.10
        elif args.mode == "cloud":
            max_budget = 0.65
        else:
            max_budget = None

        # Instantiate mandatory CostTracker(s)
        trackers_to_finalize: list[CostTracker] = []
        tracker_map: dict[str, CostTracker] = {}

        if args.mode == "calibrate":
            is_local = all(MODEL_SPECS[m].rail == "local" for m in model_keys)
            tag = f"calibrate_{args.model}" if args.model else f"calibrate_{args.rail}"
            tr = CostTracker(
                study_id=STUDY_ID,
                process_tag=tag,
                results_dir=RESULTS_DIR,
                max_budget_usd=None if is_local else max_budget,
                is_local=is_local,
                flush_every=10,
            )
            trackers_to_finalize.append(tr)
            for m in model_keys:
                tracker_map[m] = tr
        elif args.mode == "pilot":
            is_local = all(MODEL_SPECS[m].rail == "local" for m in model_keys)
            tag = "pilot_local" if is_local else "pilot_cloud"
            tr = CostTracker(
                study_id=STUDY_ID,
                process_tag=tag,
                results_dir=RESULTS_DIR,
                max_budget_usd=None if is_local else max_budget,
                is_local=is_local,
                flush_every=10,
            )
            trackers_to_finalize.append(tr)
            for m in model_keys:
                tracker_map[m] = tr
        else:
            # Main cloud or local runs: dedicated per-model process_tag matching Section 9!
            for m in model_keys:
                spec = MODEL_SPECS[m]
                tr = CostTracker(
                    study_id=STUDY_ID,
                    process_tag=spec.process_tag,
                    results_dir=RESULTS_DIR,
                    max_budget_usd=None if spec.rail == "local" else max_budget,
                    is_local=(spec.rail == "local"),
                    flush_every=10,
                )
                trackers_to_finalize.append(tr)
                tracker_map[m] = tr

        def combined_cloud_spend() -> float:
            return sum(t.effective_cost_usd for t in trackers_to_finalize if not t.is_local)

        try:
            # Step 1: Ensure solo calibration is completed & locked on a shared <85% tier
            allow_step_up = args.mode == "calibrate"
            tier, cal_lock = await ensure_calibration_locked(
                client,
                model_keys,
                dataset,
                tracker_map,
                requested_tier=args.tier,
                concurrency=args.concurrency,
                deepseek_provider=deepseek_provider,
                shared_budget_cap=max_budget if args.mode == "cloud" else None,
                shared_spend_fn=combined_cloud_spend if args.mode == "cloud" else None,
                allow_tier_step_up=allow_step_up,
            )

            if args.mode == "calibrate":
                print("\n[CALIBRATE COMPLETE] Locked calibration state:")
                print(json.dumps(cal_lock, indent=2, ensure_ascii=False))
                return 0

            # Step 2: Run Pilot or Main Trajectories
            if args.mode == "pilot":
                traj_ids = list(PILOT_TRAJECTORY_IDS)
                rows_by_model: dict[str, list[dict[str, Any]]] = {}
                for mkey in model_keys:
                    spec = MODEL_SPECS[mkey]
                    solo_pct = float(cal_lock["models"][mkey]["solo_acc_pct"])
                    out_path = PILOT_RESULTS_DIR / f"pilot_{spec.output_filename}"
                    rows = await run_trajectories_for_model(
                        client,
                        spec,
                        dataset,
                        tier,
                        solo_pct,
                        traj_ids,
                        out_path,
                        tracker_map[mkey],
                        mode_label="pilot",
                        concurrency=args.concurrency,
                        deepseek_provider=deepseek_provider,
                    )
                    rows_by_model[mkey] = rows

                gate_report = evaluate_pilot_gates(rows_by_model, cal_lock)
                print("\n=== PILOT GATE REPORT ===")
                print(json.dumps(gate_report, indent=2, ensure_ascii=False))
                return 0 if gate_report["all_gates_passed"] else 2

            # Full cloud or local run (N = 30 trajectories)
            traj_ids = list(range(N_TRAJECTORIES))
            for mkey in model_keys:
                spec = MODEL_SPECS[mkey]
                solo_pct = float(cal_lock["models"][mkey]["solo_acc_pct"])
                if not cal_lock["models"][mkey]["passes_superiority_gate"]:
                    print(
                        f"[WARNING] {spec.display_name} solo accuracy {solo_pct:.1f}% >= 85.0%!",
                        flush=True,
                    )
                out_path = RESULTS_DIR / spec.output_filename
                await run_trajectories_for_model(
                    client,
                    spec,
                    dataset,
                    tier,
                    solo_pct,
                    traj_ids,
                    out_path,
                    tracker_map[mkey],
                    mode_label=args.mode,
                    concurrency=args.concurrency,
                    deepseek_provider=deepseek_provider,
                    shared_budget_cap=max_budget if args.mode == "cloud" else None,
                    shared_spend_fn=combined_cloud_spend if args.mode == "cloud" else None,
                )

            return 0

        except BudgetExceededError as exc:
            print(f"\n[BUDGET CIRCUIT BREAKER TRIGGERED] {exc}", file=sys.stderr, flush=True)
            return 3
        finally:
            for tr in trackers_to_finalize:
                summary = tr.finalize()
                print(
                    f"[COST SUMMARY] {summary['process_tag']}: "
                    f"calls={summary['calls']} | in={summary['prompt_tokens']:,} "
                    f"(cache={summary['cache_hit_rate']*100:.1f}%) | "
                    f"out={summary['completion_tokens']:,} (reas={summary['reasoning_tokens']:,}) | "
                    f"USD=${summary['effective_cost_usd']:.4f} (saved=${summary['cache_savings_usd']:.4f}) | "
                    f"elec=${summary['local_elec_usd']:.4f}",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="this study experiment runner.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["calibrate", "pilot", "cloud", "local"],
        help="Execution mode.",
    )
    parser.add_argument(
        "--rail",
        choices=["cloud", "local", "all"],
        default="cloud",
        help="Rail selector for calibrate/pilot modes.",
    )
    parser.add_argument(
        "--model",
        choices=["deepseek", "gpt6luna", "qwen3-4b", "llama-8b"],
        default=None,
        help="Single model selector (required for --mode local).",
    )
    parser.add_argument(
        "--tier",
        type=int,
        choices=[1, 2, 3],
        default=None,
        help="Optional difficulty tier override.",
    )
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent trajectory workers.")
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Hard API spend circuit breaker (defaults: 0.08 calibrate, 0.10 pilot, 0.65 cloud).",
    )
    parser.add_argument(
        "--deepseek-provider",
        choices=["sail", "deepinfra"],
        default=None,
        help="Explicit DeepSeek provider override (default: locked in results/probe_status.json).",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(async_main(args)))


if __name__ == "__main__":
    main()
