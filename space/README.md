---
title: Role Drift Demo
emoji: "\U0001F399"
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.6.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Voice agents that don't drift — OpenEnv + GRPO on Qwen2.5
---

# Role Drift Demo

Companion Space for the OpenEnv Hackathon India 2026 submission. Live-runs the
trained role-drift agent against four adversarial customer personas and scores
every turn with the same four reward detectors (`termination`, `goal`,
`instruction`, `language`) used during training.

## What it does

Production voice agents hold a roughly **500 ms** LLM latency budget, so
deployable models drift across four behavioral axes. Prompts can't fix
attractors. This demo runs a small `Qwen2.5-0.5B-Instruct` agent against
scripted-with-branching customer personas, scores every agent turn live, and
lets you compare baseline vs. trained checkpoints side by side.

## Live demo tab

1. Pick a scenario (Risha admissions or Jia workshop, paired with one of four
   adversarial personas).
2. Pick a model: **Baseline** (untrained Qwen2.5-0.5B) or **Trained** (your
   GRPO checkpoint).
3. Hit **Run rollout** — the customer simulator runs the full multi-turn
   episode, the detectors score each agent turn, and the transcript + per-turn
   penalty table appear on the right.

## Connecting the trained checkpoint

By default the **Trained** option is disabled until you set:

| Space secret           | Value                                          |
| ---------------------- | ---------------------------------------------- |
| `TRAINED_MODEL_REPO`   | e.g. `GeniusPlums/role-drift-qwen-0.5b-grpo`   |

After running the notebook end-to-end, push `outputs/grpo_final/` to a model
repo on the Hub:

```bash
hf upload GeniusPlums/role-drift-qwen-0.5b-grpo outputs/grpo_final/ . \
  --repo-type model
```

Then add the secret in the Space settings → Variables and secrets and restart.

## Static artifacts

Once you have run the notebook, upload these into the Space root so the other
tabs light up:

- `plots/reward_curve.png` → renders in the **Training curve** tab.
- `outputs/baseline_results.json`, `outputs/trained_results.json`,
  `outputs/summary_table.json` → render in the **Before vs after** tab.

```bash
hf upload GeniusPlums/role-drift-demo plots/ plots/ --repo-type space
hf upload GeniusPlums/role-drift-demo outputs/ outputs/ --repo-type space
```

## Companion notebook

`role_drift_demo.ipynb` (in the GitHub repo) executes top-to-bottom on a fresh
Colab T4 in under 60 minutes and produces every artifact this Space consumes.
