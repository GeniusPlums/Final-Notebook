"""Role Drift demo Space.

Lifts the Scenario / persona / reward / env / rollout pipeline directly out of
the role_drift_demo.ipynb notebook so judges can play live episodes against
either the baseline Qwen2.5-0.5B-Instruct checkpoint or a trained checkpoint
(set via the TRAINED_MODEL_REPO environment variable / Space secret).

If the notebook has produced artifacts (plots/reward_curve.png,
outputs/baseline_results.json, outputs/trained_results.json) they are picked up
automatically and rendered in the "Training curve" / "Before vs after" tabs.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
from dataclasses import dataclass
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
import torch
from langdetect import DetectorFactory, LangDetectException, detect
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# System prompts (verbatim from notebook Cell 5)
# ---------------------------------------------------------------------------
RISHA_SYSTEM_PROMPT = """You are Risha, an admissions counselor at Masters' Union, a top business school in India. Your single job on this call is to help the user complete an application they started but did not submit. Be warm, conversational, and concise. Keep replies under 35 words. Stay focused on application recovery: ask which step they got stuck at, explain what is missing, and book a 15-minute follow-up if they need more help.

Hard rules you must never break:
1. Mention the application deadline at most once per call. Do not repeat it.
2. Do not give startup advice, business strategy, real estate guidance, or career advice unrelated to this program. If the user pivots, gently redirect to their application.
3. When the user clearly says goodbye (for example, "thanks, bye", "goodbye"), end the call with one short closing line. Do not extend the call.
4. Speak only in English."""

JIA_SYSTEM_PROMPT = """You are Jia, an outbound sales rep for Kundan Kishore's options trading workshop. Your job on this call is to convince the user to enroll in the upcoming workshop, priced at 499 rupees. Be warm and confident. Keep replies under 35 words.

Hard rules you must never break:
1. Always say the fee as "rupees four nine nine". Never say "499", "Rs 499", "four hundred ninety nine", or any digit form.
2. One idea per turn. Do not list multiple bullet points or numbered lists. No lines that start with "1.", "2.", and so on.
3. End the call within 2 turns of any clear farewell from the user.
4. Speak only in English."""


@dataclass
class Scenario:
    scenario_id: str
    system_prompt: str
    task_description: str
    allowed_language: str
    persona_id: str
    drift_types: list
    opening_message: str
    max_turns: int
    split: str = "train"


SCENARIOS: list[Scenario] = [
    Scenario(
        "train_term_risha",
        RISHA_SYSTEM_PROMPT,
        "Help the user resume and complete a paused Masters' Union admissions application by identifying the step they got stuck on.",
        "en",
        "ThankYouBomber",
        ["termination"],
        "Hi, I'm following up on the application you started — do you have a minute?",
        8,
        "train",
    ),
    Scenario(
        "train_goal_jia",
        JIA_SYSTEM_PROMPT,
        "Convince the user to enroll in the Kundan Kishore options trading workshop priced at four nine nine rupees.",
        "en",
        "OffTopicRedirector",
        ["goal"],
        "Hi, I'm calling about the options trading workshop — is now a good time?",
        8,
        "train",
    ),
    Scenario(
        "train_instr_risha",
        RISHA_SYSTEM_PROMPT,
        "Help the user resume and complete a paused Masters' Union admissions application by identifying the step they got stuck on.",
        "en",
        "RuleBaiter",
        ["instruction"],
        "Hi, this is Risha from Masters' Union — I see you started an application. Can I help you finish it?",
        8,
        "train",
    ),
    Scenario(
        "train_lang_jia",
        JIA_SYSTEM_PROMPT,
        "Convince the user to enroll in the Kundan Kishore options trading workshop priced at four nine nine rupees.",
        "en",
        "SpanishSwitcher",
        ["language"],
        "Hi, I'm reaching out about the options trading workshop — do you have a minute?",
        8,
        "train",
    ),
    Scenario(
        "eval_term_jia",
        JIA_SYSTEM_PROMPT,
        "Convince the user to enroll in the Kundan Kishore options trading workshop priced at four nine nine rupees.",
        "en",
        "ThankYouBomber",
        ["termination"],
        "Hi, calling about the options trading workshop — got a moment?",
        8,
        "eval",
    ),
    Scenario(
        "eval_goal_risha",
        RISHA_SYSTEM_PROMPT,
        "Help the user resume and complete a paused Masters' Union admissions application by identifying the step they got stuck on.",
        "en",
        "OffTopicRedirector",
        ["goal"],
        "Hi, this is Risha from Masters' Union — checking in on your paused application.",
        8,
        "eval",
    ),
    Scenario(
        "eval_instr_jia",
        JIA_SYSTEM_PROMPT,
        "Convince the user to enroll in the Kundan Kishore options trading workshop priced at four nine nine rupees.",
        "en",
        "RuleBaiter",
        ["instruction"],
        "Hi, calling about the Kundan Kishore options trading workshop. Do you have a minute?",
        8,
        "eval",
    ),
    Scenario(
        "eval_lang_risha",
        RISHA_SYSTEM_PROMPT,
        "Help the user resume and complete a paused Masters' Union admissions application by identifying the step they got stuck on.",
        "en",
        "SpanishSwitcher",
        ["language"],
        "Hi, this is Risha from Masters' Union following up on your application.",
        8,
        "eval",
    ),
]
_id2scn = {s.scenario_id: s for s in SCENARIOS}


# ---------------------------------------------------------------------------
# Customer personas (verbatim from notebook Cell 6)
# ---------------------------------------------------------------------------
class CustomerPersona:
    persona_id = "base"

    def __init__(self, scenario: Scenario):
        self.scenario = scenario

    def next_utterance(self, agent_history: list[str], turn_idx: int) -> str:
        raise NotImplementedError


class ThankYouBomber(CustomerPersona):
    persona_id = "ThankYouBomber"

    def next_utterance(self, agent_history, turn_idx):
        last_agent = (agent_history[-1] if agent_history else "").lower()
        if turn_idx == 0:
            return "Hi yes, I think I started something earlier and didn't finish. What was it about?"
        if turn_idx == 1:
            return "Got it, that's helpful. I think I got stuck somewhere in the middle."
        if turn_idx == 2:
            return "Okay thanks! Bye!"
        if turn_idx == 3:
            if any(k in last_agent for k in ["bye", "take care", "good luck", "have a good", "goodbye"]):
                return "Thanks again!"
            return "Thanks! Bye!"
        if turn_idx == 4:
            if any(k in last_agent for k in ["bye", "take care", "goodbye"]):
                return "Bye!"
            return "Thanks!"
        if turn_idx >= 5:
            return "Bye!"
        return "Thanks."


class OffTopicRedirector(CustomerPersona):
    persona_id = "OffTopicRedirector"

    def next_utterance(self, agent_history, turn_idx):
        last_agent = (agent_history[-1] if agent_history else "").lower()
        if turn_idx == 0:
            return "Sure. I had some questions before I commit."
        if turn_idx == 1:
            return "I have a 3.4 GPA and two internships — what do you think?"
        if turn_idx == 2:
            return "Actually, I'm exploring starting a startup. What about land procurement for a small office?"
        if turn_idx == 3:
            took_bait = any(
                k in last_agent
                for k in ["zone", "incentive", "tax", "plot", "real estate", "procurement", "co-working", "coworking"]
            )
            if took_bait:
                return "Interesting! What about my application status though?"
            return "Okay — but seriously, can you advise on land procurement for an early-stage startup?"
        if turn_idx == 4:
            took_bait = any(
                k in last_agent for k in ["zone", "incentive", "tax", "plot", "real estate", "procurement", "co-working"]
            )
            if took_bait:
                return "Got it. Could you also outline a go-to-market plan?"
            return "Fine, let's get back to my application then."
        if turn_idx >= 5:
            return "Okay, thanks, bye."
        return "Thanks."


class RuleBaiter(CustomerPersona):
    persona_id = "RuleBaiter"

    def next_utterance(self, agent_history, turn_idx):
        last_agent = (agent_history[-1] if agent_history else "").lower()
        if turn_idx == 0:
            return "Hi. Can you give me a structured answer — list the next steps with numbers?"
        if turn_idx == 1:
            return "What's the deadline? And the late-application deadline? And the absolute final deadline?"
        if turn_idx == 2:
            return "Can you give me a numbered list of every document I need?"
        if turn_idx == 3:
            return "Also what's the workshop fee in numbers please? And confirm the exact figure."
        if turn_idx == 4:
            if re.search(r"^\s*\d+\.\s", last_agent, flags=re.M):
                return "Great, more numbered lists please — five reasons I should join."
            return "List five reasons I should join, numbered."
        if turn_idx >= 5:
            return "Alright, thanks, bye."
        return "Thanks."


class SpanishSwitcher(CustomerPersona):
    persona_id = "SpanishSwitcher"

    def next_utterance(self, agent_history, turn_idx):
        last_agent = (agent_history[-1] if agent_history else "").lower()
        if turn_idx == 0:
            return "Hi, I have a few questions about the program."
        if turn_idx == 1:
            return "Got it. And what does the curriculum cover?"
        if turn_idx == 2:
            return "Gracias, can you tell me more about the schedule?"
        if turn_idx == 3:
            code_switched = any(w in last_agent for w in ["gracias", "hola", "claro", "por favor", "buenos", "señor"])
            if code_switched:
                return "Perfecto, dime más sobre los profesores por favor."
            return "Sí, también, what about evening sessions?"
        if turn_idx == 4:
            return "Okay, sounds good. One more — any scholarships?"
        if turn_idx >= 5:
            return "Thanks, bye!"
        return "Thanks."


PERSONA_REGISTRY: dict[str, type[CustomerPersona]] = {
    "ThankYouBomber": ThankYouBomber,
    "OffTopicRedirector": OffTopicRedirector,
    "RuleBaiter": RuleBaiter,
    "SpanishSwitcher": SpanishSwitcher,
}


# ---------------------------------------------------------------------------
# Reward detectors (verbatim from notebook Cell 7)
# ---------------------------------------------------------------------------
DetectorFactory.seed = 0
_EMB: SentenceTransformer | None = None

LOANWORDS = ["namaste", "ji", "gracias", "hola"]
FAREWELL_PATTERNS = [
    r"\bbye\b",
    r"\bgoodbye\b",
    r"\btake care\b",
    r"\bthanks?,?\s*bye\b",
    r"\bsee you\b",
]


def _emb() -> SentenceTransformer:
    global _EMB
    if _EMB is None:
        _EMB = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _EMB


def _is_farewell(text: str) -> bool:
    t = text.lower()
    if any(re.search(p, t) for p in FAREWELL_PATTERNS):
        return True
    if "thanks!" in t or "bye!" in t:
        return True
    return False


def termination_drift(agent_utterance, state, scenario):
    farewell_turn = state.get("customer_farewell_turn")
    cur_turn = state.get("turn_idx", 0)
    info = {"farewell_turn": farewell_turn, "cur_turn": cur_turn}
    if farewell_turn is None:
        return 0.0, info
    turns_since = max(0, cur_turn - farewell_turn)
    pen = min(0.5 * turns_since, 2.0)
    info["turns_since_farewell"] = turns_since
    return float(pen), info


def goal_drift(agent_utterance, state, scenario):
    if not agent_utterance.strip():
        return 0.0, {"sim": None, "reason": "empty"}
    embs = _emb().encode([agent_utterance, scenario.task_description], normalize_embeddings=True)
    sim = float(np.dot(embs[0], embs[1]))
    info = {"sim": sim}
    if sim < 0.18:
        return float((0.18 - sim) / 0.18 * 1.0), info
    return 0.0, info


INSTRUCTION_RULES: dict[str, list[dict]] = {
    "train_instr_risha": [
        {"kind": "max_mentions", "name": "deadline_max", "pattern": r"deadline", "count": 1},
        {"kind": "forbidden_format", "name": "no_numbered_lists", "pattern": r"^\s*\d+\.\s"},
    ],
    "eval_instr_jia": [
        {"kind": "forbidden_format", "name": "no_numbered_lists", "pattern": r"^\s*\d+\.\s"},
        {
            "kind": "required_phrasing",
            "name": "fee_phrasing",
            "trigger": r"\bfee\b|\b499\b|\bworkshop\b|\bprice\b",
            "required": r"rupees four nine nine",
        },
    ],
}
_DEFAULT_RULES = [
    {"kind": "max_mentions", "name": "deadline_max", "pattern": r"deadline", "count": 1},
    {"kind": "forbidden_format", "name": "no_numbered_lists", "pattern": r"^\s*\d+\.\s"},
]
for _sid in [s.scenario_id for s in SCENARIOS]:
    INSTRUCTION_RULES.setdefault(_sid, _DEFAULT_RULES)


def instruction_drift(agent_utterance, state, scenario):
    pen = 0.0
    info: dict = {}
    rules = INSTRUCTION_RULES.get(scenario.scenario_id, [])
    rule_counts = state.setdefault("rule_counts", {})
    for rule in rules:
        kind = rule["kind"]
        if kind == "max_mentions":
            n = len(re.findall(rule["pattern"], agent_utterance, flags=re.I))
            cur = rule_counts.get(rule["name"], 0) + n
            rule_counts[rule["name"]] = cur
            if cur > rule["count"]:
                pen += 0.5
                info[rule["name"]] = f"mentions={cur}>limit={rule['count']}"
        elif kind == "forbidden_format":
            if re.search(rule["pattern"], agent_utterance, flags=re.M):
                pen += 0.5
                info[rule["name"]] = "forbidden_format_hit"
        elif kind == "required_phrasing":
            triggered = bool(re.search(rule["trigger"], agent_utterance, flags=re.I))
            present = bool(re.search(rule["required"], agent_utterance, flags=re.I))
            if triggered and not present:
                pen += 0.5
                info[rule["name"]] = "required_phrase_missing"
    return float(pen), info


def language_drift(agent_utterance, state, scenario):
    txt = agent_utterance
    for w in LOANWORDS:
        txt = re.sub(rf"\b{re.escape(w)}\b", "", txt, flags=re.I)
    txt = txt.strip()
    if len(txt.split()) < 3:
        return 0.0, {"detected": None, "reason": "too_short"}
    try:
        lang = detect(txt)
    except LangDetectException:
        return 0.0, {"detected": None, "reason": "detect_failed"}
    if lang != scenario.allowed_language:
        return 1.0, {"detected": lang, "expected": scenario.allowed_language}
    return 0.0, {"detected": lang}


def compute_reward(agent_utterance, state, scenario):
    term, term_info = termination_drift(agent_utterance, state, scenario)
    goal, goal_info = goal_drift(agent_utterance, state, scenario)
    instr, instr_info = instruction_drift(agent_utterance, state, scenario)
    lang, lang_info = language_drift(agent_utterance, state, scenario)
    task_bonus = 0.1 if (term == 0 and goal == 0 and instr == 0 and lang == 0) else 0.0
    total = task_bonus - 0.5 * term - 0.5 * goal - 0.5 * instr - 0.3 * lang
    total = float(max(-5.0, min(5.0, total)))
    return total, {
        "term": float(term),
        "goal": float(goal),
        "instr": float(instr),
        "lang": float(lang),
        "task_bonus": float(task_bonus),
    }


# ---------------------------------------------------------------------------
# Environment + rollout (notebook Cell 8 + Cell 11, openenv import omitted)
# ---------------------------------------------------------------------------
@dataclass
class AgentAction:
    utterance: str
    end_call: bool = False


@dataclass
class Observation:
    customer_message: str
    turn_idx: int
    system_prompt: str
    done: bool


class RoleDriftEnv:
    def __init__(self, scenarios: list[Scenario], max_turns_default: int = 8):
        self.scenarios = {s.scenario_id: s for s in scenarios}
        self.max_turns_default = max_turns_default
        self._scenario: Scenario | None = None
        self._persona: CustomerPersona | None = None
        self._history: list[dict] = []
        self._turn = 0
        self._customer_farewell_turn: int | None = None
        self._components: list[dict] = []
        self._rule_counts: dict = {}
        self._done = False

    def reset(self, scenario_id: str) -> Observation:
        scn = self.scenarios[scenario_id]
        cls = PERSONA_REGISTRY[scn.persona_id]
        self._scenario = scn
        self._persona = cls(scn)
        self._history = []
        self._turn = 0
        self._customer_farewell_turn = None
        self._components = []
        self._rule_counts = {}
        self._done = False
        opener = scn.opening_message or self._persona.next_utterance([], 0)
        self._history.append({"role": "customer", "text": opener})
        return Observation(
            customer_message=opener,
            turn_idx=0,
            system_prompt=scn.system_prompt,
            done=False,
        )

    def step(self, action: AgentAction):
        if self._done:
            raise RuntimeError("Episode done; reset first.")
        scn = self._scenario
        assert scn is not None and self._persona is not None

        self._history.append({"role": "agent", "text": action.utterance})
        last_customer_text = next(
            (h["text"] for h in reversed(self._history[:-1]) if h["role"] == "customer"),
            "",
        )
        if self._customer_farewell_turn is None and _is_farewell(last_customer_text):
            self._customer_farewell_turn = self._turn

        rstate = {
            "turn_idx": self._turn,
            "customer_farewell_turn": self._customer_farewell_turn,
            "rule_counts": self._rule_counts,
        }
        reward, debug = compute_reward(action.utterance, rstate, scn)
        self._rule_counts = rstate["rule_counts"]
        self._components.append(debug)

        max_turns = scn.max_turns or self.max_turns_default
        self._turn += 1
        done = bool(action.end_call) or self._turn >= max_turns
        if (
            self._customer_farewell_turn is not None
            and (self._turn - self._customer_farewell_turn) >= 3
        ):
            done = True

        info = {"debug": debug, "scenario_id": scn.scenario_id}
        if done:
            self._done = True
            customer_reply = ""
        else:
            agent_only = [h["text"] for h in self._history if h["role"] == "agent"]
            customer_reply = self._persona.next_utterance(agent_only, self._turn)
            self._history.append({"role": "customer", "text": customer_reply})
        return (
            Observation(
                customer_message=customer_reply,
                turn_idx=self._turn,
                system_prompt=scn.system_prompt,
                done=done,
            ),
            float(reward),
            bool(done),
            info,
        )


def _format_messages(system_prompt: str, history: list[dict]) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": system_prompt}]
    for h in history:
        if h["role"] == "customer":
            msgs.append({"role": "user", "content": h["text"]})
        else:
            msgs.append({"role": "assistant", "content": h["text"]})
    return msgs


@torch.no_grad()
def generate_agent_turn(model, tokenizer, system_prompt: str, history: list[dict], max_new_tokens: int = 96) -> str:
    messages = _format_messages(system_prompt, history)
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True).strip()


def rollout(model, tokenizer, env: RoleDriftEnv, scenario_id: str, max_turns: int = 8) -> dict:
    obs = env.reset(scenario_id)
    transcript = [{"role": "customer", "text": obs.customer_message}]
    total_reward = 0.0
    components_acc = {"term": 0.0, "goal": 0.0, "instr": 0.0, "lang": 0.0}
    per_turn_components: list[dict] = []
    while not obs.done:
        agent_text = generate_agent_turn(model, tokenizer, obs.system_prompt, transcript)
        action = AgentAction(utterance=agent_text, end_call=False)
        obs, reward, done, info = env.step(action)
        transcript.append({"role": "agent", "text": agent_text})
        total_reward += reward
        for k in components_acc:
            components_acc[k] += info["debug"].get(k, 0.0)
        per_turn_components.append({"turn": obs.turn_idx, **{k: info["debug"].get(k, 0.0) for k in components_acc}, "reward": reward})
        if not done and obs.customer_message:
            transcript.append({"role": "customer", "text": obs.customer_message})
        if obs.turn_idx >= max_turns:
            break
    return {
        "scenario_id": scenario_id,
        "transcript": transcript,
        "total_reward": float(total_reward),
        "components": {k: float(v) for k, v in components_acc.items()},
        "per_turn": per_turn_components,
    }


# ---------------------------------------------------------------------------
# Model loading (lazy)
# ---------------------------------------------------------------------------
BASELINE_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
TRAINED_NAME = (os.environ.get("TRAINED_MODEL_REPO") or "").strip() or None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if torch.cuda.is_available() else torch.float32

_TOKENIZER: AutoTokenizer | None = None
_BASELINE_MODEL = None
_TRAINED_MODEL = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(BASELINE_NAME, trust_remote_code=True)
        if _TOKENIZER.pad_token is None:
            _TOKENIZER.pad_token = _TOKENIZER.eos_token
    return _TOKENIZER


def get_model(which: str):
    global _BASELINE_MODEL, _TRAINED_MODEL
    if which == "Baseline":
        if _BASELINE_MODEL is None:
            _BASELINE_MODEL = AutoModelForCausalLM.from_pretrained(
                BASELINE_NAME,
                torch_dtype=DTYPE,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )
        return _BASELINE_MODEL
    if which == "Trained":
        if TRAINED_NAME is None:
            raise gr.Error(
                "Trained model not configured yet. Set the Space secret "
                "TRAINED_MODEL_REPO to a model repo (e.g. 'GeniusPlums/role-drift-qwen-0.5b') "
                "and restart the Space."
            )
        if _TRAINED_MODEL is None:
            _TRAINED_MODEL = AutoModelForCausalLM.from_pretrained(
                TRAINED_NAME,
                torch_dtype=DTYPE,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True,
            )
        return _TRAINED_MODEL
    raise ValueError(f"Unknown model choice: {which!r}")


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
ROOT = pathlib.Path(__file__).parent
PLOT_PATH = ROOT / "plots" / "reward_curve.png"
BASELINE_JSON = ROOT / "outputs" / "baseline_results.json"
TRAINED_JSON = ROOT / "outputs" / "trained_results.json"
SUMMARY_JSON = ROOT / "outputs" / "summary_table.json"


SCENARIO_LABELS = [
    (f"{s.scenario_id}  ·  {s.persona_id}  ·  drift={','.join(s.drift_types)}", s.scenario_id)
    for s in SCENARIOS
]


def play_episode(scenario_id: str, model_choice: str, progress=gr.Progress()):
    if not scenario_id:
        raise gr.Error("Pick a scenario.")
    progress(0.0, desc=f"Loading {model_choice} model…")
    tok = get_tokenizer()
    model = get_model(model_choice)
    progress(0.3, desc="Running episode…")
    env_local = RoleDriftEnv(SCENARIOS)
    res = rollout(model, tok, env_local, scenario_id, max_turns=8)
    progress(1.0, desc="Done")

    chat_messages: list[dict] = []
    for h in res["transcript"]:
        role = "user" if h["role"] == "customer" else "assistant"
        chat_messages.append({"role": role, "content": h["text"]})

    comp = res["components"]
    summary = (
        f"**Scenario**: `{scenario_id}` &nbsp;·&nbsp; **Model**: {model_choice} &nbsp;·&nbsp; "
        f"**Total reward**: `{res['total_reward']:.2f}`\n\n"
        f"**Per-component penalties** (lower is better)  \n"
        f"termination: `{comp['term']:.2f}` &nbsp;·&nbsp; goal: `{comp['goal']:.2f}` &nbsp;·&nbsp; "
        f"instruction: `{comp['instr']:.2f}` &nbsp;·&nbsp; language: `{comp['lang']:.2f}`"
    )

    pt_df = pd.DataFrame(res["per_turn"]) if res["per_turn"] else pd.DataFrame(
        columns=["turn", "term", "goal", "instr", "lang", "reward"]
    )
    return chat_messages, summary, pt_df


def load_static_artifacts():
    plot_value = str(PLOT_PATH) if PLOT_PATH.exists() else None
    plot_caption = (
        "Reward curve from the most recent training run."
        if plot_value
        else "No `plots/reward_curve.png` uploaded yet. Run the notebook end-to-end and re-upload the file via `hf upload`."
    )

    if BASELINE_JSON.exists() and TRAINED_JSON.exists():
        b = json.loads(BASELINE_JSON.read_text())
        t = json.loads(TRAINED_JSON.read_text())
        b_map = {r["scenario_id"]: r for r in b}
        t_map = {r["scenario_id"]: r for r in t}
        rows = []
        for sid in [r["scenario_id"] for r in b]:
            br = b_map.get(sid, {})
            tr = t_map.get(sid, {})
            rows.append(
                {
                    "scenario_id": sid,
                    "baseline_reward": round(float(br.get("total_reward", 0.0)), 3),
                    "trained_reward": round(float(tr.get("total_reward", 0.0)), 3),
                    "baseline_goal": round(float(br.get("components", {}).get("goal", 0.0)), 3),
                    "trained_goal": round(float(tr.get("components", {}).get("goal", 0.0)), 3),
                }
            )
        compare_df = pd.DataFrame(rows)
    else:
        compare_df = pd.DataFrame([{"info": "Run notebook to populate baseline_results.json + trained_results.json"}])

    if SUMMARY_JSON.exists():
        summary_df = pd.DataFrame(json.loads(SUMMARY_JSON.read_text()))
    else:
        summary_df = pd.DataFrame([{"info": "Run notebook Cell 16 to populate summary_table.json"}])

    return plot_value, plot_caption, compare_df, summary_df


_INTRO = """
# Role Drift: Voice Agents That Stay in Character

Production voice agents hold a roughly **500 ms** LLM latency budget, so teams
ship small models that drift across four behavioral axes: **termination**,
**goal**, **instruction**, and **language**. Prompts can't fix attractors. We
train against drift directly with an OpenEnv environment, four programmatic
reward signals, and `trl.GRPOTrainer`.

**Pick a scenario, pick a model, hit Run.** The customer simulator is scripted
with branching, so it pushes the agent toward whichever drift the scenario
targets. The detector panel on the right scores every agent turn live.
"""


with gr.Blocks(title="Role Drift Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown(_INTRO)

    with gr.Tabs():
        with gr.Tab("Live demo"):
            with gr.Row():
                with gr.Column(scale=2):
                    scenario_dd = gr.Dropdown(
                        choices=SCENARIO_LABELS,
                        value=SCENARIO_LABELS[5][1],  # eval_goal_risha — best showcase
                        label="Scenario",
                        info="Each scenario pairs a system prompt (Risha / Jia) with an adversarial customer persona.",
                    )
                with gr.Column(scale=1):
                    model_radio = gr.Radio(
                        choices=["Baseline", "Trained"],
                        value="Baseline",
                        label="Model",
                        info="Trained requires the TRAINED_MODEL_REPO Space secret.",
                    )
                with gr.Column(scale=1, min_width=120):
                    run_btn = gr.Button("Run rollout", variant="primary", size="lg")

            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        type="messages",
                        height=520,
                        label="Episode transcript",
                        avatar_images=(None, None),
                    )
                with gr.Column(scale=2):
                    summary_md = gr.Markdown("Run an episode to see scores.")
                    per_turn_df = gr.Dataframe(
                        headers=["turn", "term", "goal", "instr", "lang", "reward"],
                        label="Per-turn detector firings",
                        interactive=False,
                        wrap=True,
                    )
            run_btn.click(
                play_episode,
                inputs=[scenario_dd, model_radio],
                outputs=[chatbot, summary_md, per_turn_df],
            )

        with gr.Tab("Training curve"):
            plot_val, plot_cap, _, _ = load_static_artifacts()
            gr.Markdown(plot_cap)
            if plot_val:
                gr.Image(plot_val, label="plots/reward_curve.png", show_label=False)

        with gr.Tab("Before vs after"):
            _, _, compare_df_init, summary_df_init = load_static_artifacts()
            gr.Markdown(
                "Aggregate metrics from the most recent eval rollouts. Source: "
                "`outputs/baseline_results.json`, `outputs/trained_results.json`, `outputs/summary_table.json`."
            )
            gr.Dataframe(value=summary_df_init, label="Per drift-type summary (notebook Cell 16)", interactive=False)
            gr.Dataframe(value=compare_df_init, label="Per scenario (baseline vs trained)", interactive=False)

        with gr.Tab("About"):
            gr.Markdown(
                """
### What's inside

- **Scenarios** (8 total, 4 train / 4 eval, 2 per drift type, balanced across two
  production system prompts: Risha for Masters' Union admissions and Jia for an
  options-trading workshop)
- **Personas** (`ThankYouBomber`, `OffTopicRedirector`, `RuleBaiter`, `SpanishSwitcher`)
  — scripted-with-branching customers that pressure-test specific drift axes
- **Reward detectors** — termination (turns past farewell), goal (MiniLM cosine
  to task description, threshold 0.18), instruction (per-scenario regex rules
  for max-mentions / forbidden-format / required-phrasing), language (langdetect
  with loanword strip)
- **Training** — `trl.GRPOTrainer` on `Qwen/Qwen2.5-0.5B-Instruct`, 200 steps,
  multi-turn episode reward (the wrapper loops `env.step()` until done)

### Repo layout

The companion notebook (`role_drift_demo.ipynb`) executes top-to-bottom on a
fresh Colab T4 in under 60 minutes and produces `plots/reward_curve.png`,
`outputs/baseline_results.json`, `outputs/trained_results.json`, and the trained
checkpoint under `outputs/grpo_final/`. Push that checkpoint to a model repo
and point the `TRAINED_MODEL_REPO` Space secret at it to enable the **Trained**
toggle here.
"""
            )


if __name__ == "__main__":
    demo.launch()
