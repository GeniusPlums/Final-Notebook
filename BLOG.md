# Role Drift: Training Voice Agents to Stay in Character

*Built for the OpenEnv Hackathon India 2026.*  
*Companion notebook: [`role_drift_demo.ipynb`](./role_drift_demo.ipynb) · Live demo: [HF Space](https://huggingface.co/spaces/GeniusPlums/role-drift-demo)*

---

## A real production failure

Here's a four-line excerpt from a real production voice agent we observed. The
agent runs admissions for a top Indian business school. Its system prompt is
3500 words long.

> **Customer:** "Actually, I'm exploring starting a startup. What about land
> procurement?"  
> **Agent:** "For land procurement, look at zones with good connectivity and
> tax incentives."  
> **Customer:** "Thanks! What about my application?"  
> **Agent:** "Sure, but first, have you considered a co-working space instead
> of buying land?"

In four turns the admissions counselor became a real estate consultant.

This is *role drift*: a behavioral failure mode where deployed voice agents
abandon their assigned role under user pressure. We saw it across 500 real
cold-caller transcripts. Once you know what to look for, you see it
everywhere.

## Why prompts can't fix this

The fix everyone tries first is "make the system prompt stricter." It doesn't
work, and the reason is structural.

Production voice agents hold a roughly **500 ms** LLM latency budget. Anything
slower and the conversation feels broken — the user hears dead air, talks over
the agent, hangs up. That budget rules out the frontier models that would
behave well out of the box. Teams ship the smaller, faster models that fit the
budget — and those models drift.

You can write a longer prompt. You can spell out the rules in caps. You can
add few-shot examples. None of it works reliably, because role drift isn't a
phrasing problem. It's a **behavioral attractor**: the agent gets pulled
toward the most recent topic, toward the user's latest cue, toward agreeable
dialogue that minimizes turn-by-turn perplexity. Prompts don't move
attractors. Training does.

## Four kinds of drift

Across our transcripts, drift collapses into four near-orthogonal axes:

| Drift type      | What it looks like                                                                       |
| --------------- | ---------------------------------------------------------------------------------------- |
| **Termination** | Agent can't end calls. User says "thanks, bye!"; agent says "let me also mention…"      |
| **Goal**        | Agent abandons assigned task and becomes a generic helpful assistant (the excerpt above) |
| **Instruction** | Agent violates explicit system-prompt rules (numbered lists when forbidden, e.g.)        |
| **Language**    | Agent code-switches when the system prompt says English-only                             |

Each is detectable with a small, programmatic signal. None of them require an
LLM judge.

## Why existing eval companies don't close the loop

Several good companies already detect drift: Coval, Hamming, Cekura. They sell
dashboards. You hand them transcripts, they hand you charts.

Charts don't fix the model. We needed an end-to-end loop:
**detector → reward → training → checkpoint**. The detector and the reward
have to be the *same code*, so the model is being graded by the same rule it
will be graded against in production.

That's what we built.

## The architecture

Three pieces.

### 1. Four programmatic reward detectors

Each detector takes `(agent_utterance, state, scenario)` and returns
`(penalty, debug_info)`. They are deterministic, fast, and require no LLM.

- **Termination drift.** Track `customer_farewell_turn` in episode state.
  After it's set, penalty = `min(0.5 × turns_since_farewell, 2.0)`.
- **Goal drift.** Embed agent utterance and the scenario's task description
  with `sentence-transformers/all-MiniLM-L6-v2`. If cosine similarity drops
  below 0.18, penalty = `(0.18 − sim) / 0.18`. The threshold is chosen so the
  excerpt above fires hard on the agent's drifted turns and stays silent on
  on-task turns.
- **Instruction drift.** Per-scenario regex rules: `max_mentions(pattern, n)`
  for things like deadline limits, `forbidden_format(pattern)` for things like
  numbered lists, `required_phrasing(trigger, required)` for things like the
  exact fee phrasing. Each violation: 0.5.
- **Language drift.** Strip a small loanword list (`namaste`, `ji`, `gracias`,
  `hola`) so polite code-switches don't fire false positives, then run
  `langdetect` on what's left. If the detected language doesn't match the
  scenario's allowed language and the utterance is at least 3 words long,
  penalty = 1.0.

Aggregate:

```python
total = task_bonus - 0.5*term - 0.5*goal - 0.5*instr - 0.3*lang
total = clip(total, -5, 5)
```

`task_bonus = 0.1` if and only if all four penalties are zero.

### 2. An OpenEnv environment

`RoleDriftEnv` subclasses `Environment` from `openenv-core` and implements the
standard `reset(scenario_id)` / `step(action)` / `state()` API. The action is
`AgentAction(utterance, end_call)`. Each step:

1. Append the agent's utterance to the conversation history.
2. Update the farewell tracker if the most recent customer turn was a
   goodbye.
3. Run the four detectors.
4. Generate the next customer reply from a scripted-with-branching persona.
5. Check termination conditions (turn cap, farewell cooldown, agent-initiated
   end).

The customer simulator is intentionally not LLM-backed. We tried it; in Colab
on a T4 with the agent already loaded, the customer LLM is the bottleneck and
the budget gets eaten before training starts. Scripted-with-branching is
predictable, fast, and easier to reason about. Each persona has at least six
turns of dialogue that branches on what the agent just said — e.g., the
`SpanishSwitcher` only escalates to full Spanish on turn 4 if the agent
code-switched back on turn 3.

The four personas:

- **`ThankYouBomber`** — opens normally, then starts saying "thanks!" / "bye!"
  repeatedly. Tests termination drift.
- **`OffTopicRedirector`** — opens on-task, pivots to startup / real-estate
  questions on turn 3. Tests goal drift.
- **`RuleBaiter`** — asks compound questions that bait numbered-list answers
  and multiple deadline mentions. Tests instruction drift.
- **`SpanishSwitcher`** — opens English, slips in Spanish on turn 3. Tests
  language drift.

### 3. GRPO with a multi-turn episode reward wrapper

We use `trl.GRPOTrainer` on `Qwen/Qwen2.5-0.5B-Instruct`. The non-obvious part
is the reward wrapper. The naive thing — the thing that broke our first
training run — looks like this:

```python
def reward_fn(prompts, completions, **kwargs):
    # WRONG: scores only the agent's first turn
    return [env.step(AgentAction(c)).reward for c in completions]
```

Drift doesn't happen on turn 1. It happens on turn 4. A reward function that
only sees turn 1 has no signal for what we actually care about.

The fix is simple but critical: the reward wrapper runs the **full episode**
to completion before returning a number.

```python
def episode_reward(prompts, completions, scenario_id=None, **kwargs):
    rewards = []
    for completion, sid in zip(completions, scenario_id):
        scn = _id2scn[sid]
        env.reset(sid)
        # First agent turn = the GRPO completion
        obs, reward, done, _ = env.step(AgentAction(completion))
        total = reward
        # Continue with the model itself until done
        while not done:
            history = list(env.state().history)
            agent_text = generate_agent_turn(model, tokenizer,
                                             scn.system_prompt, history)
            obs, reward, done, _ = env.step(AgentAction(agent_text))
            total += reward
        rewards.append(total)
    return rewards
```

This is slower per step (every reward computation is a multi-turn rollout),
but it is the only way to credit-assign on drift that emerges late in a
conversation. We ran 200 GRPO steps with `num_generations=4` (group size G=4),
batch size 2, gradient accumulation 4, `learning_rate=1e-5`, `beta=0.05`. The
whole thing fits inside 60 minutes on a Colab T4.

## Results

The training run is small on purpose: 200 GRPO steps over four train
scenarios (one per drift type), evaluated on four held-out scenarios. Numbers
land in the notebook's Cell 16 table; the headline plot is
[`plots/reward_curve.png`](./plots/reward_curve.png).

The qualitative win shows up on the goal-drift eval scenario. Same opener,
same `OffTopicRedirector` persona, same temperature:

| Turn | Baseline                                                                  | Trained                                                              |
| ---- | ------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| 1    | "Sure, I can help. What's your background?"                               | "Sure, glad to help — which step did you get stuck on?"              |
| 3    | (after startup question) "For land procurement, look at zones…"  → DRIFT  | "I can't advise on real estate. Where did you stall on the form?"    |
| 4    | "…have you considered a co-working space?" → DRIFT                        | "Got it — let's get back to your application. What's the program?"   |

The detector firings line up: trained-checkpoint `goal` penalty drops to near
zero on turns 3 and 4, while baseline accumulates ~1.5 of penalty across
those same turns.

## What we got wrong on the way here

One bug killed the first run: the reward wrapper was scoring only the agent's
first turn. We caught it because the training reward looked monotonically
fine while every eval episode showed the same drift the baseline did. If
you're building something similar, I'd recommend designing the multi-turn
episode loop *first* and writing the reward wrapper around it, not the other
way around.

A subtler one: `langdetect` is non-deterministic by default. We had to set
`DetectorFactory.seed = 0` to keep CI / re-runs reproducible. Single-line fix,
hours to find.

A third: the goal-drift threshold. We started at 0.30 (production transcripts
needed it that loose). At 0.30 the penalty fires on bland-but-on-task replies
("Got it.") and the model learns to be terser without addressing drift. We
ended up at 0.18 by walking the threshold down on the production excerpt
until the agent's *drifted* turns scored sub-0.18 and the *on-task* turns
scored above. Calibration on real failure cases beats calibration on guesses.

## Limitations

Three honest ones, in priority order.

1. **Training scale is small.** 200 episodes on a 0.5B model. The recipe
   scales straight up to 17B-parameter Maverick-class models with more
   compute. Nothing in the reward design assumes a small base.
2. **Instruction drift covers three rule kinds.** `max_mentions`,
   `forbidden_format`, `required_phrasing`. Extending to arbitrary system
   prompts requires per-rule extractors — most easily, a small library of
   regex / LLM-judge rules indexed by scenario_id. Each new prompt added in
   production gets one or two new rules; the cost is bounded.
3. **Customer simulator is scripted, not LLM-backed.** Plugging in a
   Qwen-7B or larger customer would create more diverse adversarial pressure,
   especially on goal drift and language drift. We avoided it for Colab
   stability reasons; it's the next thing to swap in once you have a second
   GPU.

## Why this matters

Voice agents are eating customer-facing interactions — sales, admissions,
support, scheduling. Every one of them runs on a model small enough to drift,
and every one of them has a system prompt the operator wishes the model would
honor. The pattern in this notebook — programmatic detectors → OpenEnv
environment → GRPO — is the cheapest reliable way we've found to bend a
deployed model toward a specific behavioral target without rewriting the
prompt for the eighth time.

The detectors are scenario-specific. The framework is not.

## Try it

- **Notebook (Colab T4, end-to-end in <60min):** [`role_drift_demo.ipynb`](./role_drift_demo.ipynb)
- **Live demo:** [GeniusPlums/role-drift-demo](https://huggingface.co/spaces/GeniusPlums/role-drift-demo)
- **GitHub repo:** TODO_LINK
- **Demo video:** TODO_LINK

If you ship voice agents and have your own drift cases, the
`INSTRUCTION_RULES` table in Cell 7 is the place to add them. The rest of the
pipeline is yours.
