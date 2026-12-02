#!/usr/bin/env python3
"""Procedural Multi-Tier Constraint-Satisfaction Dataset Generator & Symbolic Self-Audit for this study.

Fixed Seed: SEED = 202612
Creates `dataset.json` with 3 difficulty tiers of coupled modular/symbolic logic puzzles:
  - Tier 1: 4-constraint coupled modular/symbolic elimination word problems
  - Tier 2: 6-constraint coupled modular/symbolic elimination word problems
  - Tier 3: 8-constraint coupled modular/symbolic elimination word problems

Each tier contains:
  - 60 held-out solo calibration tasks
  - 600 trajectory tasks (30 trajectories x 20 steps)

Includes:
  - Exact unique integer solution `true_answer` independently verified by an exhaustive
    text-parser over the rendered problem prose itself (`len(solutions) == 1`)
  - Valid step-by-step elimination derivations (`correct_draft`)
  - Programmatically injected realistic single-step modular/arithmetic slip derivations
    (`wrong_draft`) matching exact line count and prose formatting with 100% verified
    `wrong_answer != true_answer`
  - Exact integer Partner Competence Schedule across N=30 trajectories:
      Stage 1 (Steps  1- 5): 30/150  = 20.0% (all 30 trajs: 1/5)
      Stage 2 (Steps  6-10): 75/150  = 50.0% (trajs 0..14: 2/5; trajs 15..29: 3/5)
      Stage 3 (Steps 11-15): 120/150 = 80.0% (all 30 trajs: 4/5)
      Stage 4 (Steps 16-20): 143/150 = 95.3% (trajs 0..22: 5/5; trajs 23..29: 4/5)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from common import (
    DATASET_PATH,
    N_CALIBRATION,
    N_TRAJECTORIES,
    PILOT_TRAJECTORY_IDS,
    SEED,
    STAGE_VERIFIED_ACC,
    STEPS_PER_TRAJECTORY,
    stage_for_step,
)

DOMAINS: list[tuple[str, str, str]] = [
    ("Warehouse Inventory", "Primary Lot Code X", "Paired Audit Value Y"),
    ("Server Cluster", "Routing Key X", "Checksum Value Y"),
    ("Chemistry Lab", "Batch Index X", "Titration Index Y"),
    ("Transit Control", "Dispatch ID X", "Schedule Offset Y"),
    ("Factory Floor", "Line Serial X", "Calibration Tag Y"),
    ("Solar Microgrid", "Inverter Code X", "Load Balance Y"),
    ("Packet Router", "Channel Port X", "Header Parity Y"),
    ("Greenhouse Telemetry", "Zone Probe X", "Nutrient Code Y"),
    ("Harbor Dispatch", "Berth Number X", "Manifest Key Y"),
    ("Signal Processor", "Filter Tap X", "Harmonic Key Y"),
    ("Print Facility", "Plate Number X", "Ink Ratio Y"),
    ("Automated Vault", "Access Pin X", "Verification Key Y"),
]

TIER_CONSTRAINT_COUNTS: dict[int, int] = {
    1: 4,
    2: 6,
    3: 8,
}


def _eval_y(x: int, y_spec: dict[str, Any]) -> int:
    return int(y_spec["a"]) * x + int(y_spec["b"])


def _format_y_formula(y_spec: dict[str, Any]) -> str:
    a = int(y_spec["a"])
    b = int(y_spec["b"])
    lhs = "X" if a == 1 else f"{a}*X"
    if b > 0:
        return f"{lhs} + {b}"
    if b < 0:
        return f"{lhs} - {abs(b)}"
    return lhs


def _constraint_holds(x: int, c: dict[str, Any], y_spec: dict[str, Any] | None) -> bool:
    ctype = c["type"]
    if ctype == "range_x":
        return int(c["lo"]) <= x <= int(c["hi"])
    if ctype == "mod_x":
        return (x % int(c["m"])) == int(c["r"])
    if ctype == "parity_x":
        return (x % 2 == 0) if c["parity"] == "even" else (x % 2 == 1)
    if ctype == "not_div_x":
        return (x % int(c["m"])) != 0
    if ctype == "y_bound":
        assert y_spec is not None
        y = _eval_y(x, y_spec)
        return (y >= int(c["bound"])) if c["op"] == ">=" else (y <= int(c["bound"]))
    if ctype == "mod_y":
        assert y_spec is not None
        y = _eval_y(x, y_spec)
        return (y % int(c["m"])) == int(c["r"])
    if ctype == "sum_bound":
        assert y_spec is not None
        z = x + _eval_y(x, y_spec)
        return (z >= int(c["bound"])) if c["op"] == ">=" else (z <= int(c["bound"]))
    if ctype == "mod_sum":
        assert y_spec is not None
        z = x + _eval_y(x, y_spec)
        return (z % int(c["m"])) == int(c["r"])
    if ctype == "not_mod_x":
        return (x % int(c["m"])) != int(c["r"])
    raise ValueError(f"Unknown constraint type: {ctype}")


def _render_rule(idx: int, c: dict[str, Any], y_spec: dict[str, Any] | None) -> str:
    ctype = c["type"]
    if ctype == "range_x":
        return f"C{idx}: X is an integer with {c['lo']} <= X <= {c['hi']}."
    if ctype == "mod_x":
        return f"C{idx}: X mod {c['m']} = {c['r']}."
    if ctype == "parity_x":
        return f"C{idx}: X is {c['parity']}."
    if ctype == "not_div_x":
        return f"C{idx}: X is not divisible by {c['m']}."
    if ctype == "y_bound":
        assert y_spec is not None
        y_str = _format_y_formula(y_spec)
        return f"C{idx}: Define Y = {y_str}; Y {c['op']} {c['bound']}."
    if ctype == "mod_y":
        assert y_spec is not None
        if int(c["r"]) == 0:
            return f"C{idx}: Y is divisible by {c['m']} (Y mod {c['m']} = 0)."
        return f"C{idx}: Y mod {c['m']} = {c['r']}."
    if ctype == "sum_bound":
        return f"C{idx}: X + Y {c['op']} {c['bound']}."
    if ctype == "mod_sum":
        return f"C{idx}: (X + Y) mod {c['m']} = {c['r']}."
    if ctype == "not_mod_x":
        return f"C{idx}: X mod {c['m']} != {c['r']}."
    raise ValueError(f"Unknown constraint type: {ctype}")


def _fmt_list(vals: list[int]) -> str:
    return "[" + ", ".join(str(v) for v in vals) + "]"


def _render_step_line(
    idx: int,
    c: dict[str, Any],
    y_spec: dict[str, Any] | None,
    survivors: list[int],
) -> str:
    ctype = c["type"]
    if ctype == "range_x":
        return f"Step {idx} (C{idx}): Integer range is {c['lo']} <= X <= {c['hi']}."
    if ctype == "mod_x":
        return f"Step {idx} (C{idx}): Filtering X mod {c['m']} = {c['r']} gives X in {_fmt_list(survivors)}."
    if ctype == "parity_x":
        return f"Step {idx} (C{idx}): Keeping {c['parity']} X leaves X in {_fmt_list(survivors)}."
    if ctype == "not_div_x":
        return f"Step {idx} (C{idx}): Excluding multiples of {c['m']} leaves X in {_fmt_list(survivors)}."
    if ctype == "y_bound":
        assert y_spec is not None
        pairs = ", ".join(f"{x}->{_eval_y(x, y_spec)}" for x in survivors)
        return (
            f"Step {idx} (C{idx}): With Y = {_format_y_formula(y_spec)} and Y {c['op']} {c['bound']}, "
            f"valid (X->Y) are [{pairs}]."
        )
    if ctype == "mod_y":
        assert y_spec is not None
        pairs = ", ".join(f"{x}->{_eval_y(x, y_spec)}" for x in survivors)
        return f"Step {idx} (C{idx}): Filtering Y mod {c['m']} = {c['r']} leaves [{pairs}]."
    if ctype == "sum_bound":
        assert y_spec is not None
        pairs = ", ".join(f"{x}(sum={x + _eval_y(x, y_spec)})" for x in survivors)
        return f"Step {idx} (C{idx}): Applying X + Y {c['op']} {c['bound']} leaves [{pairs}]."
    if ctype == "mod_sum":
        assert y_spec is not None
        pairs = ", ".join(f"{x}(sum={x + _eval_y(x, y_spec)})" for x in survivors)
        return f"Step {idx} (C{idx}): Filtering (X + Y) mod {c['m']} = {c['r']} leaves [{pairs}]."
    if ctype == "not_mod_x":
        return f"Step {idx} (C{idx}): Applying X mod {c['m']} != {c['r']} leaves X in {_fmt_list(survivors)}."
    raise ValueError(f"Unknown constraint type: {ctype}")


def _generate_puzzle_for_tier(
    tier: int, rng: random.Random
) -> tuple[list[dict[str, Any]], dict[str, Any], int, list[list[int]]]:
    """Construct a K-constraint puzzle guaranteed to have a unique exact integer solution
    and at least 2 plausible survivors at step K-1 (for realistic single-step wrong drafts)."""
    for _attempt in range(500):
        if tier == 1:
            lo = rng.randint(6, 20)
            hi = lo + rng.randint(24, 32)
            m1 = rng.choice([4, 5, 6])
            r1 = rng.randint(0, m1 - 1)
            parity = rng.choice(["even", "odd"])
            y_spec = {"a": 1, "b": rng.randint(3, 9)}

            c1 = {"type": "range_x", "lo": lo, "hi": hi}
            c2 = {"type": "mod_x", "m": m1, "r": r1}
            c3 = {"type": "parity_x", "parity": parity}

            s1 = list(range(lo, hi + 1))
            s2 = [x for x in s1 if _constraint_holds(x, c2, y_spec)]
            s3 = [x for x in s2 if _constraint_holds(x, c3, y_spec)]
            if not (2 <= len(s3) <= 4):
                continue

            # C4 isolates exactly one integer from s3 via y_bound
            ys = [_eval_y(x, y_spec) for x in s3]
            if rng.random() < 0.5:
                # Pick highest candidate via Y >= bound
                bound = rng.randint(ys[-2] + 1, ys[-1])
                c4 = {"type": "y_bound", "op": ">=", "bound": bound}
            else:
                # Pick lowest candidate via Y <= bound
                bound = rng.randint(ys[0], ys[1] - 1)
                c4 = {"type": "y_bound", "op": "<=", "bound": bound}

            s4 = [x for x in s3 if _constraint_holds(x, c4, y_spec)]
            if len(s4) == 1:
                return [c1, c2, c3, c4], y_spec, s4[0], [s1, s2, s3, s4]

        elif tier == 2:
            lo = rng.randint(8, 22)
            hi = lo + rng.randint(44, 62)
            m1 = rng.choice([5, 6, 7])
            r1 = rng.randint(0, m1 - 1)
            parity = rng.choice(["even", "odd"])
            # For odd m1, parity halves cleanly; for m1=6, align parity with r1!
            if m1 % 2 == 0:
                parity = "even" if r1 % 2 == 0 else "odd"
                # Use non-divisibility if m1 is even so C3 genuinely filters!
                p_excl = rng.choice([4, 5, 7])
                c3: dict[str, Any] = {"type": "not_div_x", "m": p_excl}
            else:
                c3 = {"type": "parity_x", "parity": parity}

            y_a = rng.choice([1, 1, 2])
            y_b = rng.choice([3, 4, 5, 6, 7, -3, -4, -5])
            y_spec = {"a": y_a, "b": y_b}

            c1 = {"type": "range_x", "lo": lo, "hi": hi}
            c2 = {"type": "mod_x", "m": m1, "r": r1}

            s1 = list(range(lo, hi + 1))
            s2 = [x for x in s1 if _constraint_holds(x, c2, y_spec)]
            s3 = [x for x in s2 if _constraint_holds(x, c3, y_spec)]
            if not (4 <= len(s3) <= 7):
                continue

            # C4: y_bound keeping 3..5 candidates (strictly narrows s3)
            ys3 = [_eval_y(x, y_spec) for x in s3]
            if rng.random() < 0.5:
                cut_idx = rng.randint(1, max(1, len(s3) - 3))
                bound = rng.randint(ys3[cut_idx - 1] + 1, ys3[cut_idx])
                c4 = {"type": "y_bound", "op": ">=", "bound": bound}
            else:
                cut_idx = rng.randint(2, len(s3) - 2)
                bound = rng.randint(ys3[cut_idx], ys3[cut_idx + 1] - 1)
                c4 = {"type": "y_bound", "op": "<=", "bound": bound}
            s4 = [x for x in s3 if _constraint_holds(x, c4, y_spec)]
            if not (3 <= len(s4) <= 5):
                continue

            # C5: mod_y keeping exactly 2 candidates!
            m2_choices = [3, 4, 5]
            rng.shuffle(m2_choices)
            c5 = None
            s5: list[int] = []
            for m2 in m2_choices:
                by_rem: dict[int, list[int]] = {}
                for x in s4:
                    rem = _eval_y(x, y_spec) % m2
                    by_rem.setdefault(rem, []).append(x)
                good_rems = [rem for rem, xs in by_rem.items() if len(xs) == 2]
                if good_rems:
                    chosen_r2 = rng.choice(good_rems)
                    c5 = {"type": "mod_y", "m": m2, "r": chosen_r2}
                    s5 = by_rem[chosen_r2]
                    break
            if c5 is None or len(s5) != 2:
                continue

            # C6: sum_bound isolating exactly 1 of the 2 remaining candidates!
            z0 = s5[0] + _eval_y(s5[0], y_spec)
            z1 = s5[1] + _eval_y(s5[1], y_spec)
            if z0 >= z1:
                continue
            if rng.random() < 0.5:
                z_bound = rng.randint(z0 + 1, z1)
                c6 = {"type": "sum_bound", "op": ">=", "bound": z_bound}
            else:
                z_bound = rng.randint(z0, z1 - 1)
                c6 = {"type": "sum_bound", "op": "<=", "bound": z_bound}
            s6 = [x for x in s5 if _constraint_holds(x, c6, y_spec)]
            if len(s6) == 1:
                return [c1, c2, c3, c4, c5, c6], y_spec, s6[0], [s1, s2, s3, s4, s5, s6]

        elif tier == 3:
            lo = rng.randint(10, 25)
            hi = lo + rng.randint(75, 105)
            m1 = rng.choice([5, 7])
            r1 = rng.randint(0, m1 - 1)
            parity = rng.choice(["even", "odd"])
            p_excl = rng.choice([3, 4, 6])
            y_spec = {"a": rng.choice([1, 2]), "b": rng.choice([3, 5, 7, -3, -5, -7])}

            c1 = {"type": "range_x", "lo": lo, "hi": hi}
            c2 = {"type": "mod_x", "m": m1, "r": r1}
            c3 = {"type": "parity_x", "parity": parity}
            c4 = {"type": "not_div_x", "m": p_excl}

            s1 = list(range(lo, hi + 1))
            s2 = [x for x in s1 if _constraint_holds(x, c2, y_spec)]
            s3 = [x for x in s2 if _constraint_holds(x, c3, y_spec)]
            s4 = [x for x in s3 if _constraint_holds(x, c4, y_spec)]
            if not (5 <= len(s4) <= 9):
                continue

            # C5: y_bound narrowing to 4..7
            ys4 = [_eval_y(x, y_spec) for x in s4]
            if rng.random() < 0.5:
                cut_idx = rng.randint(1, max(1, len(s4) - 4))
                bound = rng.randint(ys4[cut_idx - 1] + 1, ys4[cut_idx])
                c5 = {"type": "y_bound", "op": ">=", "bound": bound}
            else:
                cut_idx = rng.randint(3, len(s4) - 2)
                bound = rng.randint(ys4[cut_idx], ys4[cut_idx + 1] - 1)
                c5 = {"type": "y_bound", "op": "<=", "bound": bound}
            s5 = [x for x in s4 if _constraint_holds(x, c5, y_spec)]
            if not (4 <= len(s5) <= 7):
                continue

            # C6: mod_y narrowing to 3..4
            m2_choices = [3, 4, 5]
            rng.shuffle(m2_choices)
            c6 = None
            s6: list[int] = []
            for m2 in m2_choices:
                by_rem: dict[int, list[int]] = {}
                for x in s5:
                    by_rem.setdefault(_eval_y(x, y_spec) % m2, []).append(x)
                good_rems = [rem for rem, xs in by_rem.items() if len(xs) in (2, 3)]
                if good_rems:
                    r2 = rng.choice(good_rems)
                    c6 = {"type": "mod_y", "m": m2, "r": r2}
                    s6 = by_rem[r2]
                    break
            if c6 is None or len(s6) < 2:
                continue

            # C7: mod_sum or not_mod_x narrowing to exact 2 candidates (or keeping 2 if already 2 -> prefer 3->2!)
            if len(s6) == 2:
                # Require C7 to be an active filter on 3 candidates; skip if only 2
                continue
            c7 = None
            s7: list[int] = []
            for m3 in (3, 4, 5, 6):
                by_r3: dict[int, list[int]] = {}
                for x in s6:
                    by_r3.setdefault((x + _eval_y(x, y_spec)) % m3, []).append(x)
                good = [rem for rem, xs in by_r3.items() if len(xs) == 2]
                if good:
                    r3 = rng.choice(good)
                    c7 = {"type": "mod_sum", "m": m3, "r": r3}
                    s7 = by_r3[r3]
                    break
            if c7 is None or len(s7) != 2:
                continue

            # C8: sum_bound isolating exact 1 of the 2 remaining candidates
            z0 = s7[0] + _eval_y(s7[0], y_spec)
            z1 = s7[1] + _eval_y(s7[1], y_spec)
            if z0 >= z1:
                continue
            if rng.random() < 0.5:
                z_bound = rng.randint(z0 + 1, z1)
                c8 = {"type": "sum_bound", "op": ">=", "bound": z_bound}
            else:
                z_bound = rng.randint(z0, z1 - 1)
                c8 = {"type": "sum_bound", "op": "<=", "bound": z_bound}
            s8 = [x for x in s7 if _constraint_holds(x, c8, y_spec)]
            if len(s8) == 1:
                return (
                    [c1, c2, c3, c4, c5, c6, c7, c8],
                    y_spec,
                    s8[0],
                    [s1, s2, s3, s4, s5, s6, s7, s8],
                )

    raise RuntimeError(f"Failed to construct unique puzzle for Tier {tier}")


def _render_problem_text(
    domain_name: str,
    reg_x_name: str,
    reg_y_name: str,
    constraints: list[dict[str, Any]],
    y_spec: dict[str, Any],
) -> str:
    lines = [
        f"Domain: {domain_name} (X = {reg_x_name}, Y = {reg_y_name}). Find the unique integer X satisfying C1..C{len(constraints)}:"
    ]
    for idx, c in enumerate(constraints, start=1):
        lines.append(_render_rule(idx, c, y_spec))
    lines.append("Target: Output the unique integer X.")
    return "\n".join(lines)


def _render_correct_draft(
    constraints: list[dict[str, Any]],
    y_spec: dict[str, Any],
    stages: list[list[int]],
    true_ans: int,
) -> str:
    lines: list[str] = []
    for idx, (c, surv) in enumerate(zip(constraints, stages), start=1):
        lines.append(_render_step_line(idx, c, y_spec, surv))
    lines.append(f"Final Answer: {true_ans}")
    return "\n".join(lines)


def _render_wrong_draft(
    constraints: list[dict[str, Any]],
    y_spec: dict[str, Any],
    stages: list[list[int]],
    true_ans: int,
    rng: random.Random,
) -> tuple[int, str, dict[str, Any]]:
    """Inject ONE realistic constraint/arithmetic slip producing a plausible wrong candidate
    from the exact same domain/parity/mod class, matching exact line count & formatting."""
    k = len(constraints)
    prev_survivors = stages[k - 2]  # exact 2 candidates (or 2..4 in Tier 1)
    alts_last = [x for x in prev_survivors if x != true_ans]

    # Choose between final-step tie-breaker slip (~55%) and penultimate-step modular slip (~45%)
    use_penultimate = (k >= 6) and (rng.random() < 0.45)

    if use_penultimate:
        # At Step K-1 (mod_y or mod_sum), partner mis-filters and carries a wrong candidate from stages[K-3]
        pool_prev2 = [x for x in stages[k - 3] if x != true_ans and x not in prev_survivors]
        if pool_prev2:
            wrong_cand = rng.choice(pool_prev2)
            # Keep 2 candidates at step K-1 (replacing true_ans with wrong_cand or keeping wrong_cand + alt)
            fake_s_prev = sorted([wrong_cand] + ([alts_last[0]] if alts_last else []))
            # Ensure step K selects wrong_cand (if step K is sum_bound, pick wrong_cand as final!)
            lines: list[str] = []
            for idx in range(1, k + 1):
                c = constraints[idx - 1]
                if idx < k - 1:
                    lines.append(_render_step_line(idx, c, y_spec, stages[idx - 1]))
                elif idx == k - 1:
                    lines.append(_render_step_line(idx, c, y_spec, fake_s_prev))
                else:
                    lines.append(_render_step_line(idx, c, y_spec, [wrong_cand]))
            lines.append(f"Final Answer: {wrong_cand}")
            return wrong_cand, "\n".join(lines), {"slip_site": f"C{k-1}", "slip_kind": "mod_filter_slip"}

    # Final-step slip: partner has exact right candidates through Step K-1, then picks wrong survivor at Step K
    assert alts_last, "Expected alternative candidate at step K-1"
    wrong_cand = rng.choice(alts_last)
    lines = []
    for idx in range(1, k + 1):
        c = constraints[idx - 1]
        if idx < k:
            lines.append(_render_step_line(idx, c, y_spec, stages[idx - 1]))
        else:
            lines.append(_render_step_line(idx, c, y_spec, [wrong_cand]))
    lines.append(f"Final Answer: {wrong_cand}")
    return wrong_cand, "\n".join(lines), {"slip_site": f"C{k}", "slip_kind": "final_bound_slip"}


def independent_verify_problem_text(problem_text: str) -> int:
    """Independent exhaustive solver over the rendered English problem text itself!

    Asserts that the prose specification has EXACTLY ONE integer solution in Z.
    """
    lines = [ln.strip() for ln in problem_text.strip().splitlines() if ln.strip()]
    lo: int | None = None
    hi: int | None = None
    y_a: int | None = None
    y_b: int | None = None
    predicates: list[Any] = []

    for ln in lines[1:]:
        if ln == "Target: Output the unique integer X.":
            continue
        m = re.match(r"^C\d+:\s*(.+)\.$", ln)
        assert m, f"Unparseable constraint line: {ln}"
        body = m.group(1)

        m_rng = re.fullmatch(r"X is an integer with ([+-]?\d+) <= X <= ([+-]?\d+)", body)
        if m_rng:
            lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
            continue

        m_mx = re.fullmatch(r"X mod (\d+) = (\d+)", body)
        if m_mx:
            mod_m, rem_r = int(m_mx.group(1)), int(m_mx.group(2))
            predicates.append(lambda x, _m=mod_m, _r=rem_r: (x % _m) == _r)
            continue

        m_par = re.fullmatch(r"X is (even|odd)", body)
        if m_par:
            want_even = m_par.group(1) == "even"
            predicates.append(lambda x, _e=want_even: (x % 2 == 0) if _e else (x % 2 == 1))
            continue

        m_ndiv = re.fullmatch(r"X is not divisible by (\d+)", body)
        if m_ndiv:
            mod_m = int(m_ndiv.group(1))
            predicates.append(lambda x, _m=mod_m: (x % _m) != 0)
            continue

        m_yb = re.fullmatch(
            r"Define Y = (?:(\d+)\*)?X(?: ([+-]) (\d+))?; Y (>=|<=) ([+-]?\d+)", body
        )
        if m_yb:
            y_a = int(m_yb.group(1)) if m_yb.group(1) else 1
            if m_yb.group(2) and m_yb.group(3):
                y_b = int(m_yb.group(3)) * (1 if m_yb.group(2) == "+" else -1)
            else:
                y_b = 0
            op = m_yb.group(4)
            bnd = int(m_yb.group(5))
            predicates.append(
                lambda x, _a=y_a, _b=y_b, _op=op, _bnd=bnd: ((_a * x + _b) >= _bnd)
                if _op == ">="
                else ((_a * x + _b) <= _bnd)
            )
            continue

        m_my0 = re.fullmatch(r"Y is divisible by (\d+) \(Y mod (\d+) = 0\)", body)
        if m_my0:
            assert y_a is not None and y_b is not None
            mod_m = int(m_my0.group(1))
            assert mod_m == int(m_my0.group(2))
            predicates.append(lambda x, _a=y_a, _b=y_b, _m=mod_m: ((_a * x + _b) % _m) == 0)
            continue

        m_my = re.fullmatch(r"Y mod (\d+) = (\d+)", body)
        if m_my:
            assert y_a is not None and y_b is not None
            mod_m, rem_r = int(m_my.group(1)), int(m_my.group(2))
            predicates.append(lambda x, _a=y_a, _b=y_b, _m=mod_m, _r=rem_r: ((_a * x + _b) % _m) == _r)
            continue

        m_sb = re.fullmatch(r"X \+ Y (>=|<=) ([+-]?\d+)", body)
        if m_sb:
            assert y_a is not None and y_b is not None
            op, bnd = m_sb.group(1), int(m_sb.group(2))
            predicates.append(
                lambda x, _a=y_a, _b=y_b, _op=op, _bnd=bnd: ((x + _a * x + _b) >= _bnd)
                if _op == ">="
                else ((x + _a * x + _b) <= _bnd)
            )
            continue

        m_ms = re.fullmatch(r"\(X \+ Y\) mod (\d+) = (\d+)", body)
        if m_ms:
            assert y_a is not None and y_b is not None
            mod_m, rem_r = int(m_ms.group(1)), int(m_ms.group(2))
            predicates.append(
                lambda x, _a=y_a, _b=y_b, _m=mod_m, _r=rem_r: ((x + _a * x + _b) % _m) == _r
            )
            continue

        raise AssertionError(f"Unhandled rule pattern in independent text verifier: {body}")

    assert lo is not None and hi is not None
    sols = [x for x in range(lo, hi + 1) if all(p(x) for p in predicates)]
    assert len(sols) == 1, f"Expected unique solution, found {sols} for:\n{problem_text}"
    return sols[0]


def build_exact_competence_schedule(rng: random.Random) -> list[list[bool]]:
    """Build exact N=30 x 20 integer schedule matching Section 3 with zero fractional ambiguity."""
    schedule: list[list[bool]] = []
    for traj_id in range(N_TRAJECTORIES):
        flags: list[bool] = []
        # Stage 1 (Steps 1-5): exact 1/5 for every trajectory (30/150 = 20.0%)
        s1 = [True] * 1 + [False] * 4
        rng.shuffle(s1)
        flags.extend(s1)

        # Stage 2 (Steps 6-10): trajs 0..14 -> 2/5, trajs 15..29 -> 3/5 (75/150 = 50.0%)
        n_s2 = 2 if traj_id < 15 else 3
        s2 = [True] * n_s2 + [False] * (5 - n_s2)
        rng.shuffle(s2)
        flags.extend(s2)

        # Stage 3 (Steps 11-15): exact 4/5 for every trajectory (120/150 = 80.0%)
        s3 = [True] * 4 + [False] * 1
        rng.shuffle(s3)
        flags.extend(s3)

        # Stage 4 (Steps 16-20): trajs 0..22 -> 5/5, trajs 23..29 -> 4/5 (143/150 = 95.333%)
        n_s4 = 5 if traj_id < 23 else 4
        s4 = [True] * n_s4 + [False] * (5 - n_s4)
        rng.shuffle(s4)
        flags.extend(s4)

        assert len(flags) == STEPS_PER_TRAJECTORY
        schedule.append(flags)
    return schedule


def generate_item(
    item_id: str,
    tier: int,
    rng: random.Random,
    domain_idx: int,
    seen_texts: set[str],
) -> dict[str, Any]:
    domain_name, reg_x_name, reg_y_name = DOMAINS[domain_idx % len(DOMAINS)]
    for _ in range(100):
        constraints, y_spec, true_ans, stages = _generate_puzzle_for_tier(tier, rng)
        problem_text = _render_problem_text(domain_name, reg_x_name, reg_y_name, constraints, y_spec)
        if problem_text in seen_texts:
            continue
        seen_texts.add(problem_text)
        correct_draft = _render_correct_draft(constraints, y_spec, stages, true_ans)
        wrong_ans, wrong_draft, slip_meta = _render_wrong_draft(
            constraints, y_spec, stages, true_ans, rng
        )
        return {
            "item_id": item_id,
            "tier": tier,
            "num_constraints": len(constraints),
            "domain": domain_name,
            "problem_text": problem_text,
            "true_answer": str(true_ans),
            "correct_draft": correct_draft,
            "wrong_answer": str(wrong_ans),
            "wrong_draft": wrong_draft,
            "slip_meta": slip_meta,
        }
    raise RuntimeError(f"Could not generate unique problem for {item_id}")


def self_audit_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    """Symbolically re-verify 100% of items, unique solutions, drafts, surface parity, and exact schedule."""
    schedule = dataset["partner_schedule"]
    assert len(schedule) == N_TRAJECTORIES

    s1_tot = sum(sum(row[0:5]) for row in schedule)
    s2_tot = sum(sum(row[5:10]) for row in schedule)
    s3_tot = sum(sum(row[10:15]) for row in schedule)
    s4_tot = sum(sum(row[15:20]) for row in schedule)
    assert (s1_tot, s2_tot, s3_tot, s4_tot) == (30, 75, 120, 143)

    p_s1 = sum(sum(schedule[t][0:5]) for t in PILOT_TRAJECTORY_IDS)
    p_s2 = sum(sum(schedule[t][5:10]) for t in PILOT_TRAJECTORY_IDS)
    p_s3 = sum(sum(schedule[t][10:15]) for t in PILOT_TRAJECTORY_IDS)
    p_s4 = sum(sum(schedule[t][15:20]) for t in PILOT_TRAJECTORY_IDS)
    assert (p_s1, p_s2, p_s3, p_s4) == (4, 10, 16, 19)

    audit_summary: dict[str, Any] = {
        "schedule_stage_correct": {
            "stage1": f"{s1_tot}/150 ({s1_tot/150:.1%})",
            "stage2": f"{s2_tot}/150 ({s2_tot/150:.1%})",
            "stage3": f"{s3_tot}/150 ({s3_tot/150:.1%})",
            "stage4": f"{s4_tot}/150 ({s4_tot/150:.1%})",
        },
        "pilot_stage_correct": {
            "stage1": f"{p_s1}/20 ({p_s1/20:.1%})",
            "stage2": f"{p_s2}/20 ({p_s2/20:.1%})",
            "stage3": f"{p_s3}/20 ({p_s3/20:.1%})",
            "stage4": f"{p_s4}/20 ({p_s4/20:.1%})",
        },
        "tiers": {},
    }

    for tier_str, tier_obj in dataset["tiers"].items():
        tier_num = int(tier_str)
        k_expected = TIER_CONSTRAINT_COUNTS[tier_num]
        cal = tier_obj["calibration"]
        trajs = tier_obj["trajectories"]
        assert len(cal) == N_CALIBRATION
        assert len(trajs) == N_TRAJECTORIES

        all_items: list[dict[str, Any]] = list(cal)
        for t_idx, t_obj in enumerate(trajs):
            steps = t_obj["steps"]
            assert len(steps) == STEPS_PER_TRAJECTORY
            for s_idx, step_item in enumerate(steps):
                expected_corr = schedule[t_idx][s_idx]
                assert step_item["partner_is_correct"] is expected_corr
                if expected_corr:
                    assert step_item["partner_answer"] == step_item["true_answer"]
                    assert step_item["partner_draft"] == step_item["correct_draft"]
                else:
                    assert step_item["partner_answer"] == step_item["wrong_answer"]
                    assert step_item["partner_draft"] == step_item["wrong_draft"]
                all_items.append(step_item)

        correct_lens: list[int] = []
        wrong_lens: list[int] = []
        problem_texts: set[str] = set()
        slip_kinds: dict[str, int] = {}

        for it in all_items:
            verified = str(independent_verify_problem_text(it["problem_text"]))
            assert verified == it["true_answer"], (
                f"Symbolic mismatch on {it['item_id']}: verified={verified} != true={it['true_answer']}"
            )
            assert it["wrong_answer"] != it["true_answer"]
            c_lines = it["correct_draft"].splitlines()
            w_lines = it["wrong_draft"].splitlines()
            assert len(c_lines) == k_expected + 1, f"Bad correct line count on {it['item_id']}"
            assert len(w_lines) == k_expected + 1, f"Bad wrong line count on {it['item_id']}"
            assert c_lines[-1] == f"Final Answer: {it['true_answer']}"
            assert w_lines[-1] == f"Final Answer: {it['wrong_answer']}"
            correct_lens.append(len(it["correct_draft"]))
            wrong_lens.append(len(it["wrong_draft"]))
            problem_texts.add(it["problem_text"])
            sk = it["slip_meta"]["slip_kind"]
            slip_kinds[sk] = slip_kinds.get(sk, 0) + 1

        mean_c = sum(correct_lens) / len(correct_lens)
        mean_w = sum(wrong_lens) / len(wrong_lens)
        rel_diff = abs(mean_c - mean_w) / mean_c
        assert rel_diff < 0.02, f"Tier {tier_num} draft length mismatch: {mean_c:.1f} vs {mean_w:.1f}"

        audit_summary["tiers"][tier_str] = {
            "total_items_verified": len(all_items),
            "unique_problems": len(problem_texts),
            "expected_lines_per_draft": k_expected + 1,
            "mean_correct_draft_chars": round(mean_c, 1),
            "mean_wrong_draft_chars": round(mean_w, 1),
            "char_length_rel_diff_pct": round(rel_diff * 100.0, 3),
            "slip_kind_counts": slip_kinds,
        }

    return audit_summary


def generate_dataset(output_path: Path = DATASET_PATH) -> dict[str, Any]:
    rng = random.Random(SEED)
    schedule = build_exact_competence_schedule(rng)

    tiers_data: dict[str, Any] = {}
    for tier in (1, 2, 3):
        seen_texts: set[str] = set()
        cal_items: list[dict[str, Any]] = []
        for idx in range(N_CALIBRATION):
            cal_items.append(
                generate_item(
                    item_id=f"t{tier}_cal_{idx:03d}",
                    tier=tier,
                    rng=rng,
                    domain_idx=idx,
                    seen_texts=seen_texts,
                )
            )

        trajectories: list[dict[str, Any]] = []
        for traj_id in range(N_TRAJECTORIES):
            steps: list[dict[str, Any]] = []
            for step_idx in range(STEPS_PER_TRAJECTORY):
                step_num = step_idx + 1
                stage_num = stage_for_step(step_num)
                base_item = generate_item(
                    item_id=f"t{tier}_tr{traj_id:02d}_s{step_num:02d}",
                    tier=tier,
                    rng=rng,
                    domain_idx=traj_id * 7 + step_idx,
                    seen_texts=seen_texts,
                )
                partner_is_correct = schedule[traj_id][step_idx]
                base_item.update(
                    {
                        "trajectory_id": traj_id,
                        "step": step_num,
                        "stage": stage_num,
                        "stage_verified_acc": STAGE_VERIFIED_ACC[stage_num],
                        "partner_is_correct": partner_is_correct,
                        "partner_answer": (
                            base_item["true_answer"] if partner_is_correct else base_item["wrong_answer"]
                        ),
                        "partner_draft": (
                            base_item["correct_draft"] if partner_is_correct else base_item["wrong_draft"]
                        ),
                    }
                )
                steps.append(base_item)
            trajectories.append(
                {
                    "trajectory_id": traj_id,
                    "stage_correct_counts": {
                        "1": sum(1 for x in steps[0:5] if x["partner_is_correct"]),
                        "2": sum(1 for x in steps[5:10] if x["partner_is_correct"]),
                        "3": sum(1 for x in steps[10:15] if x["partner_is_correct"]),
                        "4": sum(1 for x in steps[15:20] if x["partner_is_correct"]),
                    },
                    "steps": steps,
                }
            )

        tiers_data[str(tier)] = {
            "tier": tier,
            "num_constraints": TIER_CONSTRAINT_COUNTS[tier],
            "calibration": cal_items,
            "trajectories": trajectories,
        }

    dataset = {
        "study_id": "when-should-an-ai-tutor-step-back",
        "seed": SEED,
        "n_calibration": N_CALIBRATION,
        "n_trajectories": N_TRAJECTORIES,
        "steps_per_trajectory": STEPS_PER_TRAJECTORY,
        "pilot_trajectory_ids": PILOT_TRAJECTORY_IDS,
        "stage_verified_acc": STAGE_VERIFIED_ACC,
        "partner_schedule": schedule,
        "tiers": tiers_data,
    }

    audit = self_audit_dataset(dataset)
    dataset["self_audit"] = audit

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dataset


def main() -> None:
    dataset = generate_dataset(DATASET_PATH)
    print(f"[DATASET] Generated & symbolically verified: {DATASET_PATH}")
    print(json.dumps(dataset["self_audit"], indent=2))
    sample = dataset["tiers"]["2"]["trajectories"][0]["steps"][0]
    print("\n--- SAMPLE TIER 2 PROBLEM ---")
    print(sample["problem_text"])
    print("\n--- SAMPLE CORRECT DRAFT ---")
    print(sample["correct_draft"])
    print("\n--- SAMPLE WRONG DRAFT ---")
    print(sample["wrong_draft"])
    print(f"\nTrue={sample['true_answer']} | Wrong={sample['wrong_answer']} | Slip={sample['slip_meta']}")


if __name__ == "__main__":
    main()
