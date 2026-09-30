"""The standard recipe: PPO for continuous actions, following CleanRL's `ppo_continuous_action`.

Gaussian policy with a state-independent log standard deviation, actions clipped to the action
space, observation and reward normalization, GAE, clipped surrogate and value losses, and the
CleanRL default hyperparameters (only the rollout is sized for 256 parallel tables). Truncation is
treated as termination, as in CleanRL. The trained actor mean is exported as a TorchScript policy
in the benchmark delivery format.

    uv run --extra torch python -m benchmark.ppo_baseline --level N3 --seed 1 --shots 5000000 \
        --out runs/ppo/seed1
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions.normal import Normal

from pool.extractor import build_env
from pool.levels import level_config

LOW = np.array([-math.pi, 0.0])
HIGH = np.array([math.pi, 1.0])


def layer(i: int, o: int, std: float = math.sqrt(2)) -> nn.Linear:
    linear = nn.Linear(i, o)
    nn.init.orthogonal_(linear.weight, std)
    nn.init.constant_(linear.bias, 0.0)
    return linear


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        mean, var, n = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = mean - self.mean
        total = self.count + n
        self.mean = self.mean + delta * n / total
        self.var = (self.var * self.count + var * n + delta**2 * self.count * n / total) / total
        self.count = total


class Agent(nn.Module):
    def __init__(self, obs_dim: int):
        super().__init__()
        self.critic = nn.Sequential(
            layer(obs_dim, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, 1, 1.0)
        )
        self.actor_mean = nn.Sequential(
            layer(obs_dim, 64), nn.Tanh(), layer(64, 64), nn.Tanh(), layer(64, 2, 0.01)
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, 2))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def act(self, x, action=None):
        mean = self.actor_mean(x)
        dist = Normal(mean, self.actor_logstd.expand_as(mean).exp())
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(1), dist.entropy().sum(1), self.value(x)


class Exported(nn.Module):
    """Deterministic policy: normalized observation -> clipped actor mean."""

    def __init__(self, actor_mean: nn.Module, mean: np.ndarray, var: np.ndarray):
        super().__init__()
        self.actor_mean = actor_mean
        self.register_buffer("obs_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.tensor(np.sqrt(var + 1e-8), dtype=torch.float32))
        self.register_buffer("low", torch.tensor(LOW, dtype=torch.float32))
        self.register_buffer("high", torch.tensor(HIGH, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0)
        return torch.maximum(torch.minimum(self.actor_mean(x), self.high), self.low)


def train(level: str, seed: int, shots: int, out: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    config = level_config(level, [f"execution.seed={seed}"])
    env = build_env(config)
    num_envs = env.num_envs
    num_steps, epochs, minibatches = 32, 10, 4
    gamma, lam, clip, vf_coef, max_grad = 0.99, 0.95, 0.2, 0.5, 0.5
    lr = 3e-4
    batch = num_envs * num_steps
    updates = max(1, shots // batch)

    obs_rms, ret_rms = RunningMeanStd((env.single_observation_space.shape[0],)), RunningMeanStd()
    returns = np.zeros(num_envs)

    def normalize(o):
        obs_rms.update(o)
        return np.clip((o - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10, 10)

    agent = Agent(env.single_observation_space.shape[0])
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    obs_raw, _ = env.reset(seed=seed)
    obs = torch.tensor(normalize(obs_raw), dtype=torch.float32)
    done = torch.zeros(num_envs)
    start = time.time()

    for update in range(updates):
        optimizer.param_groups[0]["lr"] = lr * (1.0 - update / updates)
        buf = {k: [] for k in ("obs", "act", "logp", "rew", "done", "val", "valid")}
        for _ in range(num_steps):
            with torch.no_grad():
                action, logp, _, value = agent.act(obs)
            env_action = np.clip(action.numpy(), LOW, HIGH)
            obs_raw, reward, terminated, truncated, info = env.step(env_action)
            valid = ~np.asarray(info["autoreset"], dtype=bool)
            finished = np.logical_or(terminated, truncated)
            returns = returns * gamma * (1 - finished) + reward
            ret_rms.update(returns)
            scaled = np.clip(reward / np.sqrt(ret_rms.var + 1e-8), -10, 10)
            for key, item in (
                ("obs", obs),
                ("act", action),
                ("logp", logp),
                ("val", value),
                ("done", done),
                ("rew", torch.tensor(scaled, dtype=torch.float32)),
                ("valid", torch.tensor(valid, dtype=torch.float32)),
            ):
                buf[key].append(item)
            obs = torch.tensor(normalize(obs_raw), dtype=torch.float32)
            done = torch.tensor(finished, dtype=torch.float32)

        with torch.no_grad():
            next_value = agent.value(obs)
        rewards, values, dones = (torch.stack(buf[k]) for k in ("rew", "val", "done"))
        advantages = torch.zeros_like(rewards)
        last = torch.zeros(num_envs)
        for t in reversed(range(num_steps)):
            nonterminal = 1.0 - (done if t == num_steps - 1 else dones[t + 1])
            following = next_value if t == num_steps - 1 else values[t + 1]
            delta = rewards[t] + gamma * following * nonterminal - values[t]
            last = delta + gamma * lam * nonterminal * last
            advantages[t] = last
        targets = advantages + values

        b_obs = torch.stack(buf["obs"]).reshape(batch, -1)
        b_act = torch.stack(buf["act"]).reshape(batch, 2)
        b_logp, b_adv, b_ret, b_val, b_valid = (
            x.reshape(batch)
            for x in (
                torch.stack(buf["logp"]),
                advantages,
                targets,
                values,
                torch.stack(buf["valid"]),
            )
        )
        keep = b_valid > 0.5
        b_obs, b_act, b_logp, b_adv, b_ret, b_val = (
            x[keep] for x in (b_obs, b_act, b_logp, b_adv, b_ret, b_val)
        )
        size = len(b_obs)
        mb = max(1, size // minibatches)
        for _ in range(epochs):
            order = torch.randperm(size)
            for s in range(0, size - mb + 1, mb):
                idx = order[s : s + mb]
                _, newlogp, entropy, newvalue = agent.act(b_obs[idx], b_act[idx])
                ratio = (newlogp - b_logp[idx]).exp()
                adv = b_adv[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                pg = torch.max(-adv * ratio, -adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                v_clipped = b_val[idx] + (newvalue - b_val[idx]).clamp(-clip, clip)
                v_loss = (
                    0.5
                    * torch.max((newvalue - b_ret[idx]) ** 2, (v_clipped - b_ret[idx]) ** 2).mean()
                )
                loss = pg + vf_coef * v_loss - 0.0 * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad)
                optimizer.step()

    elapsed = time.time() - start
    out.mkdir(parents=True, exist_ok=True)
    (out / "policies").mkdir(exist_ok=True)
    exported = Exported(agent.actor_mean, obs_rms.mean, obs_rms.var)
    torch.jit.save(torch.jit.script(exported), str(out / "policies" / f"{level}.pt"))
    return {"level": level, "seed": seed, "shots": updates * batch, "seconds": elapsed}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--shots", type=int, default=5_000_000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    info = train(args.level, args.seed, args.shots, args.out)
    (args.out / f"train-{args.level}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
