"""Small discrete-action baselines for the same guarded manipulation options.

Collect on-policy episodes for PPO. Discrete SAC can also sample older transitions
from its replay buffer. Neither algorithm has access to object poses or contact flags
when choosing a grasp.
"""

import argparse
import json
import random
from collections import deque
from copy import deepcopy

import torch
from torch import nn
from torch.distributions import Categorical

from tabletop.config import MODELS, OBJECTS, cases
from tabletop.experiments import digest
from tabletop.policy import ACTIONS
from tabletop.records import write_json

from .run import BASE

DISCOUNT = 0.92
TEMPERATURE = 0.1


def encode(key):
    name, count, gap, pushed, retry, available = key.split("|")
    mask = [a in available.split(",") for a in ACTIONS]
    if name not in OBJECTS or not any(mask):
        raise ValueError("Invalid state or action mask")
    return [
        *(name == n for n in OBJECTS),
        int(count) / 2,
        gap == "tight",
        int(pushed),
        int(retry),
        *mask,
    ]


def distribution(actor, x):
    logits = actor(x).masked_fill(x[:, -len(ACTIONS) :] == 0, -torch.inf)
    return Categorical(logits=logits)


def network(outputs):
    return nn.Sequential(nn.Linear(10, 32), nn.Tanh(), nn.Linear(32, outputs))


def step(loss, optimizer):
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    optimizer.zero_grad()
    loss.backward()
    for group in optimizer.param_groups:
        nn.utils.clip_grad_norm_(group["params"], 1.0)
    optimizer.step()


class Agent:
    # The simulator's built-in online Q-table update is disabled. Neural updates
    # happen only between episodes, after all rewards have been recorded.
    training = False

    def __init__(self, kind, seed):
        if kind not in ("ppo", "sac"):
            raise ValueError("Expected ppo or sac")
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.kind = kind
        self.collecting = True
        self.actor = network(3)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=0.003)
        if kind == "ppo":
            self.critic = network(1)
        else:
            self.critic = nn.ModuleList([network(3), network(3)])
            self.target = deepcopy(self.critic).requires_grad_(False)
            self.buffer = deque(maxlen=4096)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=0.003)

    @torch.no_grad()
    def choose(self, state, allowed):
        x = torch.tensor([encode(state.key(allowed))], dtype=torch.float32)
        dist = distribution(self.actor, x)
        probs = dist.probs[0].tolist()
        index = (
            int(dist.sample().item()) if self.collecting else int(dist.probs.argmax())
        )
        scores = {a: probs[i] for i, a in enumerate(ACTIONS) if a in allowed}
        return ACTIONS[index], scores, self.collecting

    def update(self, episode):
        if not episode:
            return
        if not self.collecting or not episode[-1]["terminal"]:
            raise ValueError("Need a complete training rollout")
        if self.kind == "ppo":
            self.ppo(episode)
        else:
            self.buffer.extend(episode)
            for _ in range(4):
                self.sac(self.rng.sample(list(self.buffer), min(32, len(self.buffer))))

    @staticmethod
    def inputs(rows):
        x = torch.tensor([encode(r["state"]) for r in rows], dtype=torch.float32)
        a = torch.tensor([ACTIONS.index(r["action"]) for r in rows])
        return x, a

    def ppo(self, episode):
        x, a = self.inputs(episode)
        returns = []
        value = 0
        for r in reversed(episode):
            value = r["reward"] + DISCOUNT * value
            returns.append(value)
        target = torch.tensor(returns[::-1], dtype=torch.float32)
        with torch.no_grad():
            old = distribution(self.actor, x).log_prob(a)
            advantage = target - self.critic(x).squeeze(-1)
        for _ in range(4):
            dist = distribution(self.actor, x)
            ratio = (dist.log_prob(a) - old).exp()
            clipped = ratio.clamp(0.8, 1.2)
            gain = torch.minimum(ratio * advantage, clipped * advantage)
            step(-gain.mean() - 0.01 * dist.entropy().mean(), self.actor_opt)
            step((self.critic(x).squeeze(-1) - target).square().mean(), self.critic_opt)

    def sac(self, rows):
        x, a = self.inputs(rows)
        with torch.no_grad():
            y = torch.tensor([r["reward"] for r in rows], dtype=torch.float32)
            live = [i for i, r in enumerate(rows) if not r["terminal"]]
            if live:
                nxt = torch.tensor(
                    [encode(rows[i]["next_state"]) for i in live], dtype=torch.float32
                )
                future = distribution(self.actor, nxt)
                q = torch.minimum(*(net(nxt) for net in self.target))
                y[live] += DISCOUNT * (
                    (future.probs * q).sum(-1) + TEMPERATURE * future.entropy()
                )
        loss = sum(
            (net(x).gather(1, a[:, None]).squeeze(1) - y).square().mean()
            for net in self.critic
        )
        step(loss, self.critic_opt)
        with torch.no_grad():
            q = torch.minimum(*(net(x) for net in self.critic))
            for target, param in zip(
                self.target.parameters(), self.critic.parameters(), strict=True
            ):
                target.lerp_(param, 0.01)
        dist = distribution(self.actor, x)
        step(
            -((dist.probs * q).sum(-1) + TEMPERATURE * dist.entropy()).mean(),
            self.actor_opt,
        )


def main():
    from dataclasses import asdict
    from pathlib import Path

    from ultralytics import YOLO

    from tabletop.episode import run

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["ppo", "sac"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train", type=int, nargs="+", default=list(range(3501, 3507)))
    p.add_argument("--test", type=int, nargs="+", default=[3601, 3602])
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument(
        "--smoke", action="store_true", help="Two training tasks and one test task"
    )
    args = p.parse_args()
    if set(args.train) & set(args.test):
        p.error("Test seeds must be held out")
    torch.set_num_threads(1)
    agent = Agent(args.method, args.seed)
    weights = MODELS / "best.pt"
    model = YOLO(str(weights))
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(
        args.out / "settings.json",
        dict(
            method=args.method,
            seed=args.seed,
            detector=digest(weights),
            controller=asdict(BASE),
            smoke=args.smoke,
            train=args.train,
            test=args.test,
            trials=args.trials,
        ),
    )
    for split, seeds in (("train", args.train), ("test", args.test)):
        agent.collecting = split == "train"
        scenes = list(
            cases(
                seeds,
                args.trials,
                layouts=["single", "multi", "blocked", "clear"],
                randomized=True,
            )
        )
        if args.smoke:
            scenes = [scenes[0], scenes[2]] if agent.collecting else scenes[:1]
        with (args.out / f"{split}.jsonl").open("x") as f:
            for case in scenes:
                row = run(case, BASE, model, agent)
                if agent.collecting:
                    agent.update(row["transitions"])
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(
                    split, case.uid, row["stage"], round(row["reward"], 3), flush=True
                )
        if agent.collecting:
            write_json(
                args.out / "actor.json",
                {k: v.tolist() for k, v in agent.actor.state_dict().items()},
            )


if __name__ == "__main__":
    main()
