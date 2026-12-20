"""The same bounded option loop is used for evaluation and online Q-learning."""

from time import perf_counter

import numpy as np

from . import candidates
from .config import GUARD, Abort, Recoverable
from .execution import execute, recover
from .planning import Planner
from .policy import allowed_actions
from .world import World


def initial(case, policy):
    record = dict(
        **case.row(),
        policy=policy.kind,
        events=[],
        transitions=[],
        status="running",
        target_correct=True,
        observations=0,
        attempts=0,
        retries=0,
        camera_retries=0,
        candidates=0,
        rrt_calls=0,
        rrt_connected=0,
        planning_s=0.0,
        max_slip_m=0.0,
        release_clearance_m=None,
        error_xy_m=None,
        stage="",
        error="",
        reward=0.0,
        selected_mode="",
        decision_trace=[],
    )
    flags = (
        "push_recommended",
        "push_started",
        "push_contact",
        "push_physical",
        "push_verified",
        "obstacle_contact",
        "table_contact",
        "arm_contact",
        "payload_contact",
        "rrt_executed",
        "lifted",
        "transported",
        "released",
        "on_table",
        "placement_success",
        "success",
        "first_attempt_success",
        "recovered_success",
    )
    record.update(dict.fromkeys(flags, False))
    return record


def permitted(w, view, excluded):
    state = view.state(w)
    can_push = (
        w.cfg.allow_push
        and w.case.adaptive
        and w.case.name == "box"
        and not state.pushed
        and not state.retry
        and (state.gap < GUARD or {"top", "side"} <= excluded)
        and bool(candidates.push_directions("box", view.xy, view.others))
    )
    if can_push:
        w.log["push_recommended"] = True
    return state, allowed_actions(w.case, state, excluded, can_push)


def transition(w, policy, key, action, reward, next_state=None, actions=()):
    next_key = next_state.key(actions) if next_state and actions else None
    row = dict(
        state=key,
        action=action,
        reward=reward,
        next_state=next_key,
        next_actions=list(actions),
        terminal=not bool(actions),
    )
    if policy.training:
        row["updated_q"] = policy.table.update(key, action, reward, next_key, actions)
    w.log["transitions"].append(row)
    w.log["reward"] += reward


def loop(w, policy):
    view = w.observe("detect")
    w.stage = "initialize"
    w.fingers(0.04)
    excluded = set()
    used = set()
    state, allowed = permitted(w, view, excluded)
    if not allowed:
        w.stage = "guard"
        raise Abort("No permitted action under the clearance guard")
    # Each state exhausts two modes at most. A physical push and each guarded
    # regrasp can begin another search, with no unbounded episode loop.
    while allowed:
        w.stage = "plan"
        key = state.key(allowed)
        action, values, explore = policy.choose(state, allowed)
        w.event("decision", state=key, action=action, scores=values, explore=explore)
        w.log["decision_trace"].append(action)
        count = w.log["candidates"]
        try:
            if action == "push":
                view = w.push(view, np.random.default_rng(w.case.camera + 19))
                excluded.clear()
                reward = -0.08
            else:
                planner = Planner(w, action)
                plan = planner.choose(view.xy, used)
                if plan is None:
                    excluded.add(action)
                    reward = -0.15
                else:
                    w.log["selected_mode"] = action
                    used.add(plan.uid)
                    try:
                        execute(w, planner, plan)
                    except Recoverable as exc:
                        w.event("failed_grasp", reason=str(exc), candidate=plan.uid)
                        if w.log["retries"] >= w.cfg.retries:
                            raise
                        view = recover(w, planner, plan)
                        excluded.clear()
                        reward = -0.30
                    else:
                        cost = min(0.15, 0.001 * (w.log["candidates"] - count))
                        transition(w, policy, key, action, 1.0 - cost)
                        w.log["success"] = True
                        return
        except Abort:
            collision = any(
                w.log[k]
                for k in (
                    "obstacle_contact",
                    "table_contact",
                    "arm_contact",
                    "payload_contact",
                )
            )
            transition(w, policy, key, action, -1.5 if collision else -1.0)
            raise
        state, allowed = permitted(w, view, excluded)
        transition(w, policy, key, action, reward if allowed else -1.0, state, allowed)
    raise Abort("No permitted action or screened grasp remains")


def run(case, cfg, model, policy, images=None):
    log = initial(case, policy)
    if images:
        images.mkdir(parents=True, exist_ok=False)
    w = World(case, cfg, model, log, images)
    try:
        with w:
            loop(w, policy)
    except Abort as exc:
        log["error"] = str(exc)
        w.event("abort", reason=str(exc))
    log.update(
        status="complete",
        stage=w.stage,
        seconds=perf_counter() - w.t0,
        target_correct=bool(log["observations"] and log["target_correct"]),
        first_attempt_success=bool(log["success"] and log["attempts"] == 1),
        recovered_success=bool(log["success"] and log["attempts"] > 1),
    )
    return log
