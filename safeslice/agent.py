"""Safe-Slice agent: a LangGraph control loop

    observe -> detect (shift detector tool) -> [plan (LLM, only when triggered)] -> allocate
            (CVaR-PPO allocator tool) -> verify (verifier/repair tool) -> action

The planner (LLM or rule-based) never writes the allocation itself. It chooses which
allocator to use (nominal / conservative CVaR policy) and the per-slice safety margins
the verifier enforces. Every action reaching the network passes the verifier.

Also contains the LLM-only baseline (WirelessAgent / LLM-xApp style): the LLM proposes the
allocation directly with an in-prompt self-check, and no independent verifier. By default it
decides every 10-min step, the same cadence as every other method.

All components are vectorised over N parallel episodes; each episode keeps its own plan.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph

from .env import SLICES, SliceEnv
from .safety import ShiftDetector, Verifier

DEFAULT_PLAN = {"allocator": "nominal", "margin": {"eMBB": 1.0, "URLLC": 1.0, "mMTC": 1.0}, "reason": "default"}


# --------------------------------------------------------------------------- LLM client
def groq_keys() -> list[str]:
    """API keys in fallback order: GROQ_API_KEY, then GROQ_API_KEY_2, GROQ_API_KEY_3, ..."""
    keys, n = [os.environ.get("GROQ_API_KEY", "")], 2
    while os.environ.get(f"GROQ_API_KEY_{n}"):
        keys.append(os.environ[f"GROQ_API_KEY_{n}"]); n += 1
    return [k.strip() for k in keys if k and k.strip()]


class GroqLLM:
    """Groq chat client with retries, rate-limit handling, JSON output and a disk cache
    (so interrupted evaluations can resume without re-spending tokens).

    Several API keys can be given (see `groq_keys`). When the active key is rate-limited the
    client switches to the key that becomes available soonest, and only waits when every key
    is limited. An invalid key is skipped for the rest of the run."""

    def __init__(self, model: str, cache_path: str | Path | None = None, min_interval: float = 4.5,
                 temperature: float = 0.0):
        from groq import Groq
        self.clients = [Groq(api_key=k) for k in groq_keys()]   # none -> replay cache only
        self.ready_at = [0.0] * len(self.clients)   # time.time() until which each key is limited
        self.active = 0
        self.model, self.temperature, self.min_interval = model, temperature, min_interval
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, Any] = {}
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line); self.cache[rec["key"]] = rec
        self._last = 0.0
        self.calls = 0
        self.tokens = 0
        self.busy = 0.0   # wall seconds inside __call__ (API, pacing waits, retries)

    @property
    def client(self):
        return self.clients[self.active] if self.clients else None

    def _pick_key(self) -> None:
        """Make the soonest-available key active and wait until it is usable."""
        now = time.time()
        if self.ready_at[self.active] <= now:
            return
        best = min(range(len(self.clients)), key=lambda j: self.ready_at[j])
        if best != self.active:
            print(f"[GroqLLM] key {self.active + 1} rate-limited "
                  f"({(self.ready_at[self.active] - now) / 60:.1f} min) -> using key {best + 1}", flush=True)
            self.active = best
        if self.ready_at[best] == float("inf"):
            raise RuntimeError("Every Groq API key was rejected as invalid.")
        wait = self.ready_at[best] - now
        if wait > 0:
            time.sleep(min(wait, 600))

    def __call__(self, system: str, user: str, key: str) -> tuple[dict, float, bool]:
        """Returns (parsed_json, latency_s, from_cache). Latency of cached calls is the
        latency measured when the call was originally made."""
        key = f"{key}|{hash_text(system)}"   # a changed system prompt never replays a stale answer
        if key in self.cache:
            rec = self.cache[key]
            return rec["out"], rec["latency"], True
        if not self.clients:
            raise RuntimeError("GROQ_API_KEY is not set and this prompt is not in the cache "
                               "(results/llm_cache.jsonl). Add a key to .env to make new LLM calls.")
        t_first = time.perf_counter()
        try:
            return self._call(system, user, key, t_first)
        finally:
            self.busy += time.perf_counter() - t_first

    def _call(self, system, user, key, t_first):
        bad_json = 0
        for attempt in range(40):
            self._pick_key()
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            t0 = time.perf_counter()
            try:
                self._last = time.time()
                extra = {"reasoning_effort": "low"} if "gpt-oss" in self.model else {}
                # after an invalid-JSON generation, retry once with some sampling diversity
                temp = self.temperature if bad_json == 0 else 0.7
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=temp, max_tokens=600, **extra,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                lat = time.perf_counter() - t0
                text = resp.choices[0].message.content
                out = json.loads(text)
                self.calls += 1
                self.tokens += getattr(resp.usage, "total_tokens", 0) or 0
                return self._store(key, out, lat, getattr(resp.usage, "total_tokens", 0)), lat, False
            except Exception as e:  # rate limits / transient errors / bad JSON
                msg = str(e)
                if "json_validate_failed" in msg or "Failed to validate JSON" in msg or isinstance(e, json.JSONDecodeError):
                    bad_json += 1
                    self.calls += 1
                    if bad_json >= 2:
                        # invalid output twice: the controller keeps its previous decision
                        lat = time.perf_counter() - t_first
                        return self._store(key, {"_error": "invalid_json"}, lat, 0), lat, False
                    continue
                if "invalid_api_key" in msg or "Error code: 401" in msg:
                    print(f"[GroqLLM] key {self.active + 1} is invalid, skipping it", flush=True)
                    self.ready_at[self.active] = float("inf")
                    continue
                m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)(m?s)", msg)
                if m:
                    delay = (float(m.group(1) or 0) * 3600 + float(m.group(2) or 0) * 60
                             + float(m.group(3)) / (1000 if m.group(4) == "ms" else 1))
                else:
                    delay = 2 ** min(attempt, 6)
                if "rate_limit" in msg or "429" in msg:
                    # mark this key as limited; the next attempt switches key or waits
                    self.ready_at[self.active] = time.time() + delay + 0.5
                    continue
                if attempt >= 3:
                    break
                time.sleep(min(delay + 0.5, 600))
        raise RuntimeError(f"LLM call failed after retries: {msg[:300]}")

    def _store(self, key: str, out: dict, lat: float, tokens: int) -> dict:
        rec = {"key": key, "out": out, "latency": lat, "model": self.model, "tokens": tokens}
        self.cache[key] = rec
        if self.cache_path:
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return out


# --------------------------------------------------------------------------- planners
PLANNER_SYSTEM = """You plan for Safe-Slice, which shares B={B:g} Mbps between 3 network slices. SLAs: eMBB gets >=95% of demand; URLLC needs allocation >= demand+1.8 Mbps (5 ms latency); mMTC backlog <= 24 Mb. Unreserved bandwidth goes to best effort, so over-reserving wastes capacity.
You do not allocate. You set: allocator = "nominal" (efficient CVaR policy) or "conservative" (reserves more); margin per slice in [1.0, 3.0] = multiplier on the verifier's demand upper-forecast (1.0 = calibrated for normal traffic). Raise a slice's margin only if its traffic has shifted (detector SHIFT, high z, forecast exceedances, violations); otherwise keep 1.0.
Reply JSON only: {"allocator":"nominal|conservative","margin":{"eMBB":x,"URLLC":x,"mMTC":x},"reason":"<short>"}"""


def planner_context(i: int, t: int, env: SliceEnv, det: dict | None, stats: dict, plan: dict, mu_tod: np.ndarray,
                    trigger: str) -> str:
    hh, mm = divmod(t * 10, 60)
    m = plan["margin"]
    lines = [f"{hh:02d}:{mm:02d} trigger={trigger}; current allocator={plan['allocator']} "
             f"margins={m['eMBB']:g}/{m['URLLC']:g}/{m['mMTC']:g}"]
    for k, s in enumerate(SLICES):
        line = f"{s}: last6={[round(float(a)) for a in env.hist[i, :, k]]} normal~{float(mu_tod[k]):.0f}"
        if det is not None:
            line += (f" z={det['z'][i, k]:.1f} PH={det['stat'][i, k]:.0f}/{env_h(det)} "
                     f"{'SHIFT' if det['flag'][i, k] else 'ok'} exceed={det['exceed_rate'][i, k]:.2f}")
        line += f" viol6={int(stats['viol6'][i, k])}"
        lines.append(line)
    lines.append(f"repairs6={int(stats['repair6'][i])} mMTC_backlog={env.q[i]:.0f}Mb")
    return "\n".join(lines)


def env_h(det: dict) -> str:
    return f"{det.get('h', 0):.0f}"


def sanitize_plan(p: dict) -> dict:
    out = {"allocator": "conservative" if str(p.get("allocator", "")).lower().startswith("cons") else "nominal",
           "margin": {}, "reason": str(p.get("reason", ""))[:200]}
    m = p.get("margin", {}) if isinstance(p.get("margin"), dict) else {}
    for s in SLICES:
        try:
            out["margin"][s] = float(np.clip(float(m.get(s, 1.0)), 1.0, 3.0))
        except (TypeError, ValueError):
            out["margin"][s] = 1.0
    return out


class RulePlanner:
    name = "rule"

    def plan(self, i, t, env, det, stats, cur, mu_tod, trigger):
        if det is None or not det["flag"][i].any():
            return dict(DEFAULT_PLAN), 0.0
        m = {s: (1.6 if det["flag"][i, k] else 1.0) for k, s in enumerate(SLICES)}
        return {"allocator": "conservative", "margin": m, "reason": "shift flagged"}, 0.0


class LLMPlanner:
    name = "llm"

    def __init__(self, llm: GroqLLM, tag: str):
        self.llm, self.tag = llm, tag

    def plan(self, i, t, env, det, stats, cur, mu_tod, trigger):
        ctx = planner_context(i, t, env, det, stats, cur, mu_tod, trigger)
        key = f"{self.tag}|{self.llm.model}|{hash_text(ctx)}"
        out, lat, _ = self.llm(PLANNER_SYSTEM.replace("{B:g}", f"{env.cfg.B:g}"), ctx, key)
        if "_error" in out:
            return dict(cur, reason="LLM output invalid - kept previous plan"), lat
        return sanitize_plan(out), lat


def hash_text(s: str) -> str:
    import hashlib
    return hashlib.sha1(s.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- Safe-Slice graph
class AgentState(TypedDict, total=False):
    obs: np.ndarray
    t: int
    det: Any
    plan_idx: list
    triggers: list
    proposal: np.ndarray
    action: np.ndarray
    report: Any
    llm_latency: np.ndarray


@dataclass
class SafeSliceAgent:
    policies: dict                      # {"nominal": Policy, "conservative": Policy}
    verifier: Verifier | None
    detector: ShiftDetector | None
    planner: Any                        # RulePlanner | LLMPlanner | None
    forecaster: Any = None              # safety model used by the exceedance monitor
    replan_every: int = 18              # periodic review every 3 h
    defer_infeasible: bool = True       # verifier keeps the proposal when its floors do not fit in B
    intents: list | None = None         # per episode: validated Intent or None (see intent.py)
    intent_priority: bool = False       # opt-in: intended slice keeps its floor when the floors do not fit
    repair: Any = None                  # RiskRepair: risk-optimal allocation when the floors do not fit (v2)
    name: str = "safe_slice"
    log: list = field(default_factory=list)

    def __post_init__(self):
        g = StateGraph(AgentState)
        g.add_node("detect", self._detect)
        g.add_node("plan", self._plan)
        g.add_node("allocate", self._allocate)
        g.add_node("verify", self._verify)
        g.set_entry_point("detect")
        g.add_conditional_edges("detect", lambda s: "plan" if s["plan_idx"] else "allocate",
                                {"plan": "plan", "allocate": "allocate"})
        g.add_edge("plan", "allocate")
        g.add_conditional_edges("allocate", lambda s: "verify" if self.verifier is not None else END,
                                {"verify": "verify", END: END})
        g.add_edge("verify", END)
        self.graph = g.compile()

    # ---- lifecycle
    def reset(self, env: SliceEnv) -> None:
        self.env = env
        n = env.N
        self.plans = [dict(DEFAULT_PLAN, margin=dict(DEFAULT_PLAN["margin"])) for _ in range(n)]
        self.last_plan_t = np.full(n, -10_000)
        self.plan_flag = np.zeros((n, 3), bool)   # detector flags at the time of each episode's last plan
        self.viol_hist = np.zeros((n, 6, 3))
        self.repair_hist = np.zeros((n, 6))
        self.upper_pred = None
        self.n_plans = np.zeros(n, int)
        self.last_flags = np.zeros((n, 3), bool)
        self.intent_ref = np.full(n, np.nan)       # slice demand when each episode's intent window opened
        if self.detector is not None:
            self.detector.reset(n)

    def observe_outcome(self, info: dict, repaired: np.ndarray) -> None:
        self.viol_hist = np.concatenate([self.viol_hist[:, 1:], info["viol"][:, None]], 1)
        self.repair_hist = np.concatenate([self.repair_hist[:, 1:], repaired[:, None]], 1)

    # ---- graph nodes
    def _detect(self, s: AgentState) -> AgentState:
        env, t = self.env, s["t"]
        det = None
        if self.detector is not None and self.upper_pred is not None:
            det = self.detector.update(t - 1, env.last_demand, self.upper_pred)
            det["h"] = self.detector.h
            self.last_flags = det["flag"]
        triggers = []
        for i in range(env.N):
            trig = None
            if self.planner is None:
                pass
            elif self.last_plan_t[i] < 0:
                trig = "start of episode"
            elif det is not None and (det["flag"][i] != self.plan_flag[i]).any() and t - self.last_plan_t[i] >= 2:
                trig = "shift detector state changed"
            elif self.viol_hist[i].sum() >= 3 and t - self.last_plan_t[i] >= 6:
                trig = "repeated SLA violations"
            elif t - self.last_plan_t[i] >= self.replan_every:
                trig = "periodic review"
            if trig:
                triggers.append((i, trig))
        return {"det": det, "plan_idx": [i for i, _ in triggers], "triggers": triggers}

    def _plan(self, s: AgentState) -> AgentState:
        env, t = self.env, s["t"]
        lat = np.zeros(env.N)
        stats = {"viol6": self.viol_hist.sum(1), "repair6": self.repair_hist.sum(1)}
        mu = np.exp(self.detector.mu[min(t, env.T - 1)]) - 1.0 if self.detector is not None else np.zeros(3)
        for i, trig in s["triggers"]:
            plan, l = self.planner.plan(i, t, env, s["det"], stats, self.plans[i], mu, trig)
            self.plans[i] = plan; self.last_plan_t[i] = t; self.n_plans[i] += 1; lat[i] = l
            if s["det"] is not None:
                self.plan_flag[i] = s["det"]["flag"][i]
            self.log.append({"ep": int(env.ep[i]), "t": t, "trigger": trig, "plan": plan, "llm_latency": l})
        return {"llm_latency": lat}

    def _allocate(self, s: AgentState) -> AgentState:
        obs = s["obs"]
        x = np.zeros((len(obs), 3))
        kinds = np.array([p["allocator"] for p in self.plans])
        for kind, pol in self.policies.items():
            idx = np.where(kinds == kind)[0]
            if len(idx):
                x[idx] = pol(obs[idx])
        return {"proposal": x, "action": x}

    def _verify(self, s: AgentState) -> AgentState:
        env = self.env
        margin = np.array([[p["margin"][k] for k in SLICES] for p in self.plans])
        floors = self.verifier.floors(env.last_demand, env.q, margin, env.t, self._intent_demand())
        x, rep = self.verifier.project(s["proposal"], floors, self.verifier.pt, defer=self.defer_infeasible,
                                       priority=self.intent_slice if self.intents is not None and self.intent_priority else None,
                                       repair=self.repair)
        return {"action": x, "report": rep}

    def _intent_demand(self) -> np.ndarray | float:
        """Lower bound on the demand forecast: load x the slice's demand when the intent window opened."""
        if self.intents is None:
            return 0.0
        env, lo = self.env, np.zeros((self.env.N, 3))
        self.intent_slice = np.full(env.N, -1)
        for i, e in enumerate(env.ep):
            it = self.intents[e]
            if it is not None and it.start <= env.t < it.end:
                self.intent_slice[i] = it.slice
                if np.isnan(self.intent_ref[i]):
                    self.intent_ref[i] = env.last_demand[i, it.slice]
                lo[i, it.slice] = it.load * self.intent_ref[i]
        return lo

    # ---- public step
    def act(self, obs: np.ndarray) -> tuple[np.ndarray, dict]:
        t = self.env.t
        out = self.graph.invoke({"obs": obs, "t": t})
        rep = out.get("report")
        # the safety model's nominal upper forecast for this step (for the exceedance monitor)
        fc = self.verifier.fc if self.verifier is not None else self.forecaster
        if fc is not None:
            self.upper_pred = fc.upper(self.env.last_demand, 1.0, self.env.t)
        return out["action"], {"report": rep, "llm_latency": out.get("llm_latency", np.zeros(len(obs))),
                               "proposal": out["proposal"]}


# --------------------------------------------------------------------------- LLM-only baseline
LLM_ONLY_SYSTEM = """You directly allocate bandwidth (Mbps) to 3 network slices sharing B={B:g} Mbps. SLAs: eMBB gets >=95% of demand; URLLC needs allocation >= demand+1.8 Mbps (5 ms latency); mMTC backlog <= 24 Mb (backlog grows when allocation < demand). Unreserved bandwidth goes to best effort (worth half), so do not over-reserve. Your allocation is applied for the next {HOLD} minutes; next demand is unknown, so leave headroom. Self-check before answering: total <= {B:g} and each SLA met for expected demand.
Reply JSON only: {"eMBB":mbps,"URLLC":mbps,"mMTC":mbps,"reason":"<short>"}"""


@dataclass
class LLMOnlyAgent:
    llm: GroqLLM
    hold: int = 1                       # steps between LLM decisions (1 = every 10 min, like all other methods)
    name: str = "llm_only"
    log: list = field(default_factory=list)

    def reset(self, env: SliceEnv) -> None:
        self.env = env
        self.cur = np.tile([45.0, 18.0, 10.0], (env.N, 1))
        self.last = np.full(env.N, -10_000)
        self.viol_hist = np.zeros((env.N, 6, 3))

    def observe_outcome(self, info, repaired):
        self.viol_hist = np.concatenate([self.viol_hist[:, 1:], info["viol"][:, None]], 1)

    def act(self, obs):
        env, t = self.env, self.env.t
        lat = np.zeros(env.N)
        for i in range(env.N):
            if t - self.last[i] >= self.hold:
                hh, mm = divmod(t * 10, 60)
                cur = "/".join(f"{v:.0f}" for v in self.cur[i])
                ctx = [f"{hh:02d}:{mm:02d} current allocation eMBB/URLLC/mMTC={cur}"]
                for k, s in enumerate(SLICES):
                    ctx.append(f"{s}: last6={[round(float(a)) for a in env.hist[i, :, k]]} "
                               f"viol6={int(self.viol_hist[i, :, k].sum())}")
                ctx.append(f"mMTC_backlog={env.q[i]:.0f}Mb")
                ctx = "\n".join(ctx)
                out, l, _ = self.llm(LLM_ONLY_SYSTEM.replace("{B:g}", f"{env.cfg.B:g}").replace("{HOLD}", str(10 * self.hold)), ctx, f"llm_only|{self.llm.model}|{hash_text(ctx)}")
                try:
                    if "_error" not in out:
                        self.cur[i] = [max(0.0, float(out.get(s, 0.0))) for s in SLICES]
                except (TypeError, ValueError):
                    pass  # keep previous allocation on malformed output
                self.last[i] = t; lat[i] = l
                self.log.append({"ep": int(env.ep[i]), "t": t, "out": out, "llm_latency": l})
        return self.cur.copy(), {"report": None, "llm_latency": lat, "proposal": self.cur.copy()}
