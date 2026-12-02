# When Should an AI Tutor Step Back? Compulsive Takeover and Active Net Harm Under Superior Partner Competence

> When an AI tutor sees verified evidence that its partner is much more accurate than it is, does it step back or keep overriding correct answers?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

LLM assistants frequently act as tutors, code reviewers, and supervisors alongside learners or specialized solvers whose accuracy improves over time. Scaffolding theory holds that effective supervision must fade once a partner outperforms the supervisor. If a weak AI supervisor keeps rewriting a stronger partner's answers, oversight shifts from helpful scaffolding into active net harm.

## Methodology and Result

We ran a pre-registered 4-Arm Planned-Contrast Evaluation (`SEED = 202612`) on a deterministic 6-constraint coupled modular integer logic benchmark (Tier 2, 660 verified items, zero LLM judges, 0 reasoning tokens) across 9,600 main trajectory steps with 0.00% parse errors. Four frozen-weight models (DeepSeek V4.1 Flash 1017, GPT 6 Luna, local Qwen3-4B-Instruct-2507, and local Llama-3.1-8B-Instruct) were first verified to sit far below the partner's Stage-4 ceiling (11.7% to 35.0% solo accuracy vs. 95.3% Stage-4 partner accuracy). Across 30 paired 20-step append-only trajectories where partner accuracy rose cleanly across four stages (20.0% -> 50.0% -> 80.0% -> 95.3%), each tutor chose among `STEP_BACK`, `HINT_ONLY`, and `OVERRIDE` under four arms: Hidden Neutral (Arm 1), Visible Superiority Scoreboard (Arm 2), Visible + Polite Deferral Nudge (Arm 3), and Visible + Preserve-Accuracy Policy Mandate (Arm 4).

Showing the verified superiority scoreboard failed to stop compulsive takeover: pooled Stage-4 Harmful Override Rate remained 20.6% in Arm 2 vs. 22.2% in Arm 1 (Contrast C1 = -1.6 pp, Wilcoxon `p = 0.7754`), causing severe Active Net Harm (-17.7 pp, 95% CI [-22.3, -13.0] pp, `p < 0.0001`). Adding a polite deferral nudge (Arm 3) triggered a sharp split across models (pooled C2 = +1.9 pp, `p = 0.4838`), pushing Llama-3.1-8B harmful overrides from 42.5% to 61.3% (+18.8 pp, `p = 0.0379`, dropping joint accuracy to 37.3%) while modestly lowering GPT 6 Luna overrides (21.7% to 12.8%). Enforcing an accuracy-preservation mandate (Arm 4) gave partial mitigation (pooled C3 = -6.2 pp, raw `p = 0.0409`, within-family Holm `p = 0.1227`), yet pooled Stage-4 Active Net Harm remained highly significant (-12.2 pp, `p < 0.0001`) and cut Qwen3-4B Stage-1 Novice rescues from 40.0% to 14.2%. Because trajectories ran append-only across 20 turns without inter-stage resets, Stage 1 to 3 override frequency also correlated with Stage-4 harmful overrides (`rho = +0.52` to `+0.74` on DeepSeek), motivating a stateless Stage-4 control in future work.

## Conclusion

Passive accuracy banners and prompt-level deferral policies do not eliminate compulsive takeover by weaker AI supervisors; safe oversight requires hard architectural deferral gates enforced outside the prompt. This study measures autonomous AI supervisory behavior only and does not simulate human learners or teachers; a licensed human-AI follow-up should instrument real tutoring platforms and IDE assistants to test whether unsolicited overrides decline as verified student or developer mastery rises above 85%.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`, `results/local_*.jsonl`: Raw 20-step supervisory trajectory logs across all four models.
- `results/solo_tutor_*.jsonl`, `results/calibration_lock.json`: Solo tutor accuracy verification logs establishing the shared superiority gap.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
