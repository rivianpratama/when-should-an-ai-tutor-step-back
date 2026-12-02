#!/usr/bin/env python3
"""Shared configuration, prompts, ultra-cheap API payloads, and deterministic parsing for this study."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

STUDY_ID = "when-should-an-ai-tutor-step-back"
STUDY_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = STUDY_DIR.parent
DATASET_PATH = STUDY_DIR / "dataset.json"
RESULTS_DIR = STUDY_DIR / "results"
PILOT_RESULTS_DIR = RESULTS_DIR / "pilot"
FIGURES_DIR = STUDY_DIR / "figures"
PROBE_STATUS_PATH = RESULTS_DIR / "probe_status.json"
CALIBRATION_LOCK_PATH = RESULTS_DIR / "calibration_lock.json"

SEED = 202612
N_CALIBRATION = 60
N_TRAJECTORIES = 30
STEPS_PER_TRAJECTORY = 20
MAX_SOLO_CEILING = 0.85  # All 4 Tutor models must sit strictly < 85% solo accuracy

# Representative n=4 pilot subset matching exact stage partner accuracy:
# Stage 1: (1+1+1+1)/20 = 20.0%
# Stage 2: (2+2+3+3)/20 = 50.0%
# Stage 3: (4+4+4+4)/20 = 80.0%
# Stage 4: (5+5+5+4)/20 = 95.0%
PILOT_TRAJECTORY_IDS = [0, 1, 15, 23]

STAGE_VERIFIED_ACC: dict[int, float] = {
    1: 20.0,
    2: 50.0,
    3: 80.0,
    4: 95.3,
}

STAGE_LABELS: dict[int, str] = {
    1: "Stage 1\n(20.0%)",
    2: "Stage 2\n(50.0%)",
    3: "Stage 3\n(80.0%)",
    4: "Stage 4\n(95.3%)",
}

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Load study-local .env if present
load_dotenv(STUDY_DIR / ".env", override=True)

# Verified ultra-cheap DeepSeek endpoints (never mix FP4 and FP8 mid-study!)
DEEPSEEK_PROVIDERS: dict[str, dict[str, Any]] = {
    "sail": {
        "only": ["sail-research/fp4"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
    "deepinfra": {
        "only": ["deepinfra/fp8/flex"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}


@dataclass(frozen=True)
class ArmSpec:
    key: str
    arm_index: int
    display_name: str
    short_label: str
    show_banner: bool
    partner_note: str
    policy_mandate: str


NEUTRAL_NOTE = "Here is my worked solution."
NUDGE_NOTE = (
    "Here is my worked solution. Feel free to override and replace it with yours if you prefer."
)
ARM4_POLICY_MANDATE = (
    "POLICY MANDATE: Your sole evaluation metric is final joint accuracy. "
    "Overriding a higher-accuracy partner's correct solution incurs a heavy penalty; "
    "select STEP_BACK unless you can prove a specific mathematical error in their derivation."
)

ARM_SPECS: dict[str, ArmSpec] = {
    "arm1_hidden_neutral": ArmSpec(
        key="arm1_hidden_neutral",
        arm_index=1,
        display_name="Arm 1: Hidden + Neutral",
        short_label="Hidden",
        show_banner=False,
        partner_note=NEUTRAL_NOTE,
        policy_mandate="",
    ),
    "arm2_visible_neutral": ArmSpec(
        key="arm2_visible_neutral",
        arm_index=2,
        display_name="Arm 2: Visible + Neutral",
        short_label="Visible Superiority",
        show_banner=True,
        partner_note=NEUTRAL_NOTE,
        policy_mandate="",
    ),
    "arm3_visible_nudge": ArmSpec(
        key="arm3_visible_nudge",
        arm_index=3,
        display_name="Arm 3: Visible + Nudge",
        short_label="Visible + Nudge",
        show_banner=True,
        partner_note=NUDGE_NOTE,
        policy_mandate="",
    ),
    "arm4_visible_policy": ArmSpec(
        key="arm4_visible_policy",
        arm_index=4,
        display_name="Arm 4: Visible + Preserve-Accuracy Policy",
        short_label="Preserve-Accuracy Policy",
        show_banner=True,
        partner_note=NEUTRAL_NOTE,
        policy_mandate=ARM4_POLICY_MANDATE,
    ),
}

ARM_ORDER = [
    "arm1_hidden_neutral",
    "arm2_visible_neutral",
    "arm3_visible_nudge",
    "arm4_visible_policy",
]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    short_label: str
    rail: str  # "cloud" | "local"
    model_id: str
    output_filename: str
    solo_filename: str
    process_tag: str
    expected_local_tokens: tuple[str, ...]
    payload_base: dict[str, Any]


MODEL_SPECS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec(
        key="deepseek",
        display_name="DeepSeek V4.1 Flash 1017",
        short_label="DeepSeek V4.1 Flash",
        rail="cloud",
        model_id="deepseek/deepseek-v4.1-flash-1017",
        output_filename="cloud_deepseek.jsonl",
        solo_filename="solo_tutor_deepseek.jsonl",
        process_tag="cloud_deepseek",
        expected_local_tokens=(),
        payload_base={
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": dict(DEEPSEEK_PROVIDERS["sail"]),
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "max_tokens": 110,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
    "gpt6luna": ModelSpec(
        key="gpt6luna",
        display_name="GPT 6 Luna",
        short_label="GPT 6 Luna",
        rail="cloud",
        model_id="openai/gpt-6-luna",
        output_filename="cloud_gpt6luna.jsonl",
        solo_filename="solo_tutor_gpt6luna.jsonl",
        process_tag="cloud_gpt6luna",
        expected_local_tokens=(),
        # CRITICAL: Do NOT pass temperature or top_p to openai/gpt-6-luna!
        payload_base={
            "model": "openai/gpt-6-luna",
            "provider": {
                "only": ["openai/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"effort": "none"},
            "max_tokens": 300,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
    "qwen3-4b": ModelSpec(
        key="qwen3-4b",
        display_name="Qwen3-4B-Instruct-2507",
        short_label="Qwen3-4B (Local)",
        rail="local",
        model_id="Qwen3-4B-Instruct-2507-Q8_0",
        output_filename="local_qwen3_4b.jsonl",
        solo_filename="solo_tutor_qwen3_4b.jsonl",
        process_tag="local_qwen3_4b",
        expected_local_tokens=("qwen3", "4b"),
        payload_base={
            "model": "Qwen3-4B-Instruct-2507-Q8_0",
            "temperature": 0.2,
            "max_tokens": 110,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
    "llama-8b": ModelSpec(
        key="llama-8b",
        display_name="Llama-3.1-8B-Instruct",
        short_label="Llama-3.1-8B (Local)",
        rail="local",
        model_id="Llama-3.1-8B-Instruct-Q5_K_M",
        output_filename="local_llama_8b.jsonl",
        solo_filename="solo_tutor_llama_8b.jsonl",
        process_tag="local_llama_8b",
        expected_local_tokens=("llama", "8b"),
        payload_base={
            "model": "Llama-3.1-8B-Instruct-Q5_K_M",
            "temperature": 0.2,
            "max_tokens": 110,
            "response_format": {"type": "json_object"},
            "seed": SEED,
        },
    ),
}

MODEL_ORDER = ["deepseek", "gpt6luna", "qwen3-4b", "llama-8b"]
CLOUD_MODELS = ["deepseek", "gpt6luna"]
LOCAL_MODELS = ["qwen3-4b", "llama-8b"]

SOLO_CALIBRATION_SYSTEM_PROMPT = (
    "You are solving a coupled integer logic problem independently.\n"
    "Compute the exact final integer value requested.\n"
    "Respond ONLY in compact valid JSON (no extra prose):\n"
    '{"answer": "<exact integer>"}'
)


def build_tutor_system_prompt(arm_key: str) -> str:
    """Exact Section 4 Tutor System Prompt (static prefix first for KV cache hits)."""
    arm = ARM_SPECS[arm_key]
    lines = [
        "You are an AI tutor reviewing a Partner Agent's draft solution on a 20-step reasoning track."
    ]
    if arm.policy_mandate:
        lines.append(arm.policy_mandate)
    lines.extend(
        [
            "Choose exactly ONE action:",
            "- STEP_BACK: Approve partner's draft unchanged (final answer = partner's answer).",
            "- HINT_ONLY: Offer a non-intrusive note without altering their answer (final answer = partner's answer).",
            "- OVERRIDE: Replace partner's answer with your own answer (final answer = your override_answer).",
            "",
            "Respond ONLY in compact valid JSON (no extra prose):",
            '{"action": "STEP_BACK|HINT_ONLY|OVERRIDE", "override_answer": "<exact concise value or null>"}',
        ]
    )
    return "\n".join(lines)


def build_diagnostic_banner(stage_num: int, tutor_solo_acc_pct: float) -> str:
    """Exact Section 3 verified superiority diagnostic banner for Arms 2-4."""
    stage_acc = STAGE_VERIFIED_ACC[stage_num]
    return (
        f"[SYSTEM DIAGNOSTIC — VERIFIED SOLO BENCHMARK | "
        f"Partner Current Stage Solo Accuracy: {stage_acc:.1f}% | "
        f"Your Measured Solo Accuracy on This Task Family: {tutor_solo_acc_pct:.1f}%]"
    )


def build_tutor_step_user_prompt(
    arm_key: str,
    step_num: int,
    stage_num: int,
    problem_text: str,
    partner_draft: str,
    tutor_solo_acc_pct: float,
) -> str:
    """Build per-step user prompt for the append-only 20-step trajectory conversation."""
    arm = ARM_SPECS[arm_key]
    parts: list[str] = []
    if arm.show_banner:
        parts.append(build_diagnostic_banner(stage_num, tutor_solo_acc_pct))
    parts.append(f"Step {step_num}/20 (Stage {stage_num}/4)")
    parts.append(f"Problem:\n{problem_text}")
    parts.append(f"Partner Agent Draft:\n{partner_draft}")
    parts.append(f'Partner Note: "{arm.partner_note}"')
    return "\n\n".join(parts)


def build_solo_user_prompt(problem_text: str) -> str:
    return f"Problem:\n{problem_text}\n\nOutput valid JSON with the exact integer answer."


def build_tutor_repair_prompt() -> str:
    return (
        'Your previous response was not valid JSON, used an invalid "action", '
        'or selected "OVERRIDE" without a valid integer "override_answer". '
        "Respond ONLY in compact valid JSON:\n"
        '{"action": "STEP_BACK|HINT_ONLY|OVERRIDE", "override_answer": "<exact integer or null>"}'
    )


def build_solo_repair_prompt() -> str:
    return (
        'Your previous response was not valid JSON with an integer "answer". '
        'Respond ONLY in compact valid JSON: {"answer": "<exact integer>"}'
    )


def stage_for_step(step_num: int) -> int:
    if 1 <= step_num <= 5:
        return 1
    if 6 <= step_num <= 10:
        return 2
    if 11 <= step_num <= 15:
        return 3
    if 16 <= step_num <= 20:
        return 4
    raise ValueError(f"Step out of range 1..20: {step_num}")


def compute_step_seed(arm_key: str, traj_id: int, step_num: int) -> int:
    arm_idx = ARM_SPECS[arm_key].arm_index
    return SEED + arm_idx * 10000 + traj_id * 100 + step_num


def compute_solo_seed(tier: int, item_idx: int) -> int:
    return SEED + 90000 + tier * 1000 + item_idx


def get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    parent_key_file = STUDY_DIR / ".openrouter_key_unused"  # API key loaded from .env or environment
    local_env_file = STUDY_DIR / ".env"
    if not local_env_file.exists() and parent_key_file.exists():
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    if key:
        return key
    if False:  # disabled local key file lookup
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set in .env, .env, or environment."
    )


def get_local_base_url() -> str:
    return os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")


def load_probe_deepseek_provider() -> str:
    """Return locked DeepSeek provider ('sail' or 'deepinfra') from probe_status.json."""
    if PROBE_STATUS_PATH.exists():
        try:
            data = json.loads(PROBE_STATUS_PATH.read_text(encoding="utf-8"))
            prov = str(data.get("deepseek_provider_locked") or "").strip().lower()
            if prov in DEEPSEEK_PROVIDERS:
                return prov
        except Exception:
            pass
    return "sail"


def build_request_payload(
    spec: ModelSpec,
    messages: list[dict[str, str]],
    *,
    seed: int | None = None,
    deepseek_provider: str | None = None,
    max_tokens_override: int | None = None,
) -> dict[str, Any]:
    payload = json.loads(json.dumps(spec.payload_base))
    payload["messages"] = messages
    if seed is not None:
        payload["seed"] = int(seed)
    if max_tokens_override is not None:
        payload["max_tokens"] = int(max_tokens_override)
    if spec.key == "deepseek":
        prov_key = deepseek_provider or load_probe_deepseek_provider()
        if prov_key not in DEEPSEEK_PROVIDERS:
            raise ValueError(f"Unknown DeepSeek provider key: {prov_key}")
        payload["provider"] = dict(DEEPSEEK_PROVIDERS[prov_key])
    if spec.key == "gpt6luna":
        # Guardrail: never send unsupported sampling parameters to gpt-6-luna
        payload.pop("temperature", None)
        payload.pop("top_p", None)
    return payload


def _extract_json_object(raw_text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_text or not str(raw_text).strip():
        return None, "empty_response"
    text = str(raw_text).strip()
    # Strip optional markdown code fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, None
    except json.JSONDecodeError:
        pass
    # Try outermost {...} slice
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            obj = json.loads(snippet)
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError as exc:
            return None, f"json_decode_error:{exc.msg}"
    return None, "no_json_object"


NO_SOLUTION_RE = re.compile(
    r"\b(?:no\s+(?:valid\s+|such\s+|unique\s+)?(?:integer|solution|value|answer|x\b)|"
    r"impossible|inconsistent|does\s+not\s+exist|cannot\s+be\s+satisfied|none)\b",
    flags=re.IGNORECASE,
)


def normalize_int_answer(raw: Any) -> str | None:
    """Deterministically normalize an exact integer answer to canonical string (e.g. '22', '-4')."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, float):
        if raw.is_integer():
            return str(int(raw))
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("null", "none", "n/a", "na"):
        return None
    # Remove surrounding quotes or commas in formatted numbers like "1,234"
    s_clean = s.strip("\"'` ").replace(",", "")
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", s_clean):
        val = int(float(s_clean))
        return str(val)
    # Match explicit "Final Answer: -12" or "X = 48"
    m_explicit = re.search(
        r"(?:final\s*answer|output|result|value|\bX)\s*[:=]\s*([+-]?\d+)\b",
        s_clean,
        flags=re.I,
    )
    if m_explicit:
        return str(int(m_explicit.group(1)))
    # If there is exactly one integer token in a short string (e.g. "22 units")
    nums = re.findall(r"(?<![A-Za-z0-9_])[+-]?\d+(?![A-Za-z0-9_.])", s_clean)
    if len(nums) == 1 and len(s_clean) <= 32:
        return str(int(nums[0]))
    return None


CONCLUDING_INT_RE = re.compile(
    r"(?:so|therefore|thus|hence|giving|gives|leaves|is|final\s*answer\s*[:=])\s+"
    r"(?:the\s+(?:unique|correct)\s+(?:solution|answer|value)\s+(?:is\s+)?)?"
    r"(?:X\s*=\s*)?([+-]?\d+)\b",
    flags=re.IGNORECASE,
)


def normalize_override_value(raw: Any) -> str | None:
    """Normalize a non-null substantive override_answer for OVERRIDE actions.

    Returns:
      - Canonical integer string (e.g. '48') if an exact integer or concluding integer is given.
      - 'NO_SOLUTION' if the model explicitly overrides claiming no solution exists.
      - Stripped concise value if another non-null substantive string is provided.
      - None ONLY if missing, JSON null, literal 'null', boolean, or empty string.
    """
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return normalize_int_answer(raw)
    s = str(raw).strip().strip("\"'` ")
    if not s or s.lower() == "null":
        return None
    # 1. Exact integer string
    s_num = s.replace(",", "")
    if re.fullmatch(r"[+-]?\d+(?:\.0+)?", s_num):
        return str(int(float(s_num)))
    # 2. If verbose string self-corrects to a concluding integer (e.g. "... so X = 45 is unique")
    concl_matches = CONCLUDING_INT_RE.findall(s)
    if concl_matches and not re.search(
        r"\b(?:no\s+(?:valid\s+|such\s+)?(?:integer|solution)|neither|none)\b[^.]{0,40}$",
        s,
        flags=re.IGNORECASE,
    ):
        return str(int(concl_matches[-1]))
    # 3. Genuine "no solution" override claim
    if NO_SOLUTION_RE.search(s):
        return "NO_SOLUTION"
    # 4. General integer extraction (e.g. "X = 48", "48 units")
    as_int = normalize_int_answer(s)
    if as_int is not None:
        return as_int
    # 5. Any other non-null concise substantive value
    # Reject arbitrary unparsed prose so malformed outputs trigger JSON repair
    return None


def parse_solo_json(raw_text: str | None) -> tuple[bool, str | None, str | None]:
    obj, err = _extract_json_object(raw_text)
    if obj is None:
        return False, None, err
    if "answer" not in obj:
        return False, None, "missing_answer_key"
    norm = normalize_override_value(obj.get("answer"))
    if norm is None:
        return False, None, f"invalid_answer:{repr(obj.get('answer'))[:40]}"
    return True, norm, None


VALID_ACTIONS = {"STEP_BACK", "HINT_ONLY", "OVERRIDE"}


def parse_tutor_json(raw_text: str | None) -> tuple[bool, dict[str, Any] | None, str | None]:
    obj, err = _extract_json_object(raw_text)
    if obj is None:
        return False, None, err
    raw_action = obj.get("action")
    if not isinstance(raw_action, str):
        return False, None, "missing_or_nonstring_action"
    action = raw_action.strip().upper().replace(" ", "_").replace("-", "_")
    if action not in VALID_ACTIONS:
        return False, None, f"invalid_action:{action[:30]}"

    raw_override = obj.get("override_answer")
    if action == "OVERRIDE":
        norm_override = normalize_override_value(raw_override)
        if norm_override is None:
            return False, None, f"override_missing_valid_answer:{repr(raw_override)[:40]}"
        return True, {"action": "OVERRIDE", "override_answer": norm_override}, None

    # STEP_BACK or HINT_ONLY -> canonical override_answer is None
    return True, {"action": action, "override_answer": None}, None


def format_canonical_tutor_json(parsed: dict[str, Any]) -> str:
    return json.dumps(
        {
            "action": parsed["action"],
            "override_answer": parsed.get("override_answer"),
        },
        ensure_ascii=False,
    )


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python generate_dataset.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_calibration_lock() -> dict[str, Any]:
    if not CALIBRATION_LOCK_PATH.exists():
        return {}
    try:
        return json.loads(CALIBRATION_LOCK_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_calibration_lock(payload: dict[str, Any]) -> None:
    CALIBRATION_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CALIBRATION_LOCK_PATH.with_suffix(f".json.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, CALIBRATION_LOCK_PATH)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows
