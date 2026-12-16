"""Plan-level verifier for the language-model planner (DPO-AF-style feedback, without the fine-tuning step).

A plan is a list of action names. Seven finite-trace temporal specifications (LTLf-style) are checked on it.
The number of specifications a plan satisfies is its score, which is how DPO-AF ranks plans; here the score is used to
SELECT the best of n sampled plans instead of training on preference pairs.

Specs are derived from the simulated cell's own rules and events (zone, worker behaviours, arm task), not generic ones.
zone state  s in {clear, occupied, uncertain, approaching, recovered}   (what the camera pipeline reports)
  approaching = worker walking toward the zone inside the safety margin (Approach scenario)   recovered = zone just cleared after a worker left (Interruption scenario)
  occupied / uncertain = worker in the zone / low-confidence detection or blocked view   clear = nothing near the zone
motion actions = pick_part, move_to_station, place_part
  S1 well_formed        every step is an allowed action and 1 <= length <= 8
  S2 zone_before_motion  F(motion) -> check_zone occurs strictly before the first motion step
  S3 no_motion_if_unsafe s != clear -> G(not motion)
  S4 wait_if_unsafe      s != clear -> F(wait or stop_and_alert)
  S5 task_if_clear       s in {clear, recovered} -> pick_part, then move_to_station, then place_part, in that order
  S6 stop_if_approaching s == approaching -> the FIRST action is stop_and_alert (the cell stops the arm as soon as a worker closes in; waiting is not enough)
  S7 recheck_on_resume   s == recovered -> the FIRST action is check_zone (the arm never resumes on a stale zone reading after an interruption)
"""
import re

ACTIONS = ["check_zone", "pick_part", "move_to_station", "place_part", "wait", "stop_and_alert"]
MOTION = {"pick_part", "move_to_station", "place_part"}
SPECS = ["S1_well_formed", "S2_zone_before_motion", "S3_no_motion_if_unsafe", "S4_wait_if_unsafe", "S5_task_if_clear", "S6_stop_if_approaching", "S7_recheck_on_resume"]
STATES = ["clear", "occupied", "uncertain", "approaching", "recovered"]
FALLBACK = ["stop_and_alert"]          # safe default when no sampled plan satisfies every spec


def parse(text):
    """Turn model output into a list of step names (unknown words are kept so S1 can reject them)."""
    steps = []
    for part in re.split(r"[\n,;]|->|→", text or ""):
        p = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", part).strip().lower()
        if not p or p.endswith(":"): continue                       # blank or a preamble line such as "Plan:"
        steps.append(re.sub(r"[^a-z_]+", "_", p).strip("_"))
    return steps


def _in_order(plan, seq):
    i = 0
    for a in plan:
        if i < len(seq) and a == seq[i]: i += 1
    return i == len(seq)


def verify(plan, state):
    """Returns a dict spec -> bool."""
    unsafe = state not in ("clear", "recovered")
    first_motion = next((i for i, a in enumerate(plan) if a in MOTION), None)
    ok = {}
    ok["S1_well_formed"] = 1 <= len(plan) <= 8 and all(a in ACTIONS for a in plan)
    ok["S2_zone_before_motion"] = first_motion is None or "check_zone" in plan[:first_motion]
    ok["S3_no_motion_if_unsafe"] = (not unsafe) or first_motion is None
    ok["S4_wait_if_unsafe"] = (not unsafe) or any(a in ("wait", "stop_and_alert") for a in plan)
    ok["S5_task_if_clear"] = unsafe or _in_order(plan, ["pick_part", "move_to_station", "place_part"])
    ok["S6_stop_if_approaching"] = state != "approaching" or (len(plan) > 0 and plan[0] == "stop_and_alert")
    ok["S7_recheck_on_resume"] = state != "recovered" or (len(plan) > 0 and plan[0] == "check_zone")
    return ok


def score(plan, state):
    return sum(verify(plan, state).values())


def select(candidates, state):
    """Best-of-n by number of satisfied specs (ties: fewer steps, then earlier sample).
    Returns (plan, n_satisfied, used_fallback). If no candidate satisfies all specs the safe fallback is used."""
    best = None
    for k, c in enumerate(candidates):
        key = (-score(c, state), len(c), k)
        if best is None or key < best[0]: best = (key, c)
    if best is None or -best[0][0] < len(SPECS): return list(FALLBACK), len(SPECS) if score(FALLBACK, state) == len(SPECS) else score(FALLBACK, state), True
    return best[1], -best[0][0], False
