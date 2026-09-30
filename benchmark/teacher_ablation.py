"""What in the search teacher decides whether the student aims? A controlled ablation.

Same tables, same student, same training; only the teacher that labels each table changes. Every teacher
tries angles around the line from the cue ball to the own ball at a fixed intensity and labels the table
with the centre of the widest band of winning angles. Three factors, taken from what the agents built:

    criterion     "any": the own ball falls (first contact on it, cue ball not pocketed), cushions allowed;
                  "contact": also no cushion before the contact (the ball may bank into the pocket);
                  "clean": also no cushion before the pocket and no other ball falls
                  (the criterion of the human process and of the recipe)
    intensity     0.92 (typical of the agents without the recipe) or 0.65 (the recipe)
    resolution    0.63 deg (64 angles in +-20 deg), 0.16 deg (256 angles), or 0.16 deg then 0.01 deg
                  (128 angles in +-0.6 deg around the coarse label), the teacher of the recipe run that aims

The student maps the observation to an offset around the cue-to-own-ball line (sectors + residual, as in the
agents' networks), is trained on the labels with the four reflections of the table, and plays at the
teacher's intensity. Measured on tables nobody trained on: pocketing, gain over hitting the ball straight at
the same intensity, and the share of shots within 0.3 deg of a ghost-ball angle.

    python -m benchmark.teacher_ablation --tables 8000 --out analysis/mecanismo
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

from benchmark.aim_analysis import analyse
from benchmark.direct_hit import DirectHit
from benchmark.geometry import POCKET_COUNT, candidates
from pool.backend.engine.contract import Action, State
from pool.backend.engine.factory import build_engine
from pool.evaluate import TorchScriptPolicy, evaluate
from pool.extractor import build_env
from pool.levels import level_config

CUE_BALL = 0
HALF = math.radians(20.0)
TRAIN_SEED = 50_000_000
TEST_SEED = 777_000_000


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def widest_centre(mask: np.ndarray, offsets: np.ndarray) -> float | None:
    """Centre of the widest run of True in mask, in the units of offsets."""
    best, start, best_len = None, None, 0
    for i, value in enumerate(list(mask) + [False]):
        if value and start is None:
            start = i
        if not value and start is not None:
            if i - start > best_len:
                best_len, best = i - start, (start, i - 1)
            start = None
    return None if best is None else float(0.5 * (offsets[best[0]] + offsets[best[1]]))


def win_masks(digest, k: int, own: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(any, contact, clean) winning masks over the k shots of a batch."""
    any_ = np.zeros(k, dtype=bool)
    contact = np.zeros(k, dtype=bool)
    clean = np.zeros(k, dtype=bool)
    for j in range(k):
        fallen = list(digest.balls_pocketed(j))
        if own not in fallen or CUE_BALL in fallen or digest.first_contact[j] != own:
            continue
        any_[j] = True
        contact[j] = digest.cushions_before_contact[j] == 0
        clean[j] = contact[j] and fallen == [own] and digest.cushions_before_pocket[j][0] == 0
    return any_, contact, clean


def shoot(engine, state: State, i: int, angles: np.ndarray, intensity: float):
    k = len(angles)
    batch = State(
        position=np.repeat(state.position[i : i + 1], k, 0),
        velocity=np.repeat(state.velocity[i : i + 1], k, 0),
        mode=np.repeat(state.mode[i : i + 1], k, 0),
        on_table=np.repeat(state.on_table[i : i + 1], k, 0),
    )
    return engine.shoot(batch, Action(angle=wrap(angles), intensity=np.full(k, intensity))).digest


TEACHERS = ("any_92_16", "contact_92_16", "clean_92_16", "any_65_16", "contact_65_16", "clean_65_63", "clean_65_16",
            "clean_65_01")
INTENSITY = {"92": 0.92, "65": 0.65}


def label_tables(level: str, tables: int) -> dict:
    coarse = np.linspace(-HALF, HALF, 256)
    fine = np.linspace(-math.radians(0.6), math.radians(0.6), 128)
    config = level_config(level)
    engine_c = build_engine(level_config(level, overrides=["execution.batch_size=256"]))
    engine_f = build_engine(level_config(level, overrides=["execution.batch_size=128"]))
    sampler = build_env(level_config(level, overrides=["execution.batch_size=64"]))
    first_own = config.balls.first_target
    last_own = (config.balls.first_opponent or config.balls.total) - 1
    numbered = config.balls.total - 1
    obs_rows = []
    labels = {k: [] for k in TEACHERS}
    ghost_gap = {k: [] for k in TEACHERS}
    seed, seen, t0 = TRAIN_SEED, 0, time.time()
    while seen < tables:
        observation, _ = sampler.reset(seed=seed)
        seed += 64
        state = sampler.state
        cand = candidates(observation, config)
        angle = cand.angle.reshape(len(observation), numbered, POCKET_COUNT)
        legal = cand.legal.reshape(len(observation), numbered, POCKET_COUNT)
        for i in range(len(observation)):
            if seen >= tables:
                break
            seen += 1
            cue = state.position[i, CUE_BALL]
            owns = [b for b in range(first_own, last_own + 1) if state.on_table[i, b]]
            if not owns:
                continue
            own = min(owns, key=lambda b: float(np.hypot(*(state.position[i, b] - cue))))
            ball = state.position[i, own]
            direct = math.atan2(ball[1] - cue[1], ball[0] - cue[0])
            any92, contact92, clean92 = win_masks(shoot(engine_c, state, i, direct + coarse, 0.92), len(coarse), own)
            any65, contact65, clean65 = win_masks(shoot(engine_c, state, i, direct + coarse, 0.65), len(coarse), own)
            found = {
                "any_92_16": widest_centre(any92, coarse),
                "contact_92_16": widest_centre(contact92, coarse),
                "clean_92_16": widest_centre(clean92, coarse),
                "any_65_16": widest_centre(any65, coarse),
                "contact_65_16": widest_centre(contact65, coarse),
                "clean_65_63": widest_centre(clean65[::4], coarse[::4]),
                "clean_65_16": widest_centre(clean65, coarse),
            }
            base = found["clean_65_16"]
            if base is not None:
                _, _, fclean = win_masks(shoot(engine_f, state, i, direct + base + fine, 0.65), len(fine), own)
                refined = widest_centre(fclean, base + fine)
                found["clean_65_01"] = base if refined is None else refined
            else:
                found["clean_65_01"] = None
            if all(v is None for v in found.values()):
                continue
            ghosts = [wrap(angle[i, own - 1, p] - direct) for p in range(POCKET_COUNT) if legal[i, own - 1, p]]
            row = observation[i].copy()
            slot = own - 1
            order = [slot] + [j for j in range(numbered) if j != slot]
            row[: numbered * 6] = row[: numbered * 6].reshape(numbered, 6)[order].reshape(-1)
            obs_rows.append(row)
            for key, value in found.items():
                labels[key].append(np.nan if value is None else value)
                if value is not None and ghosts:
                    ghost_gap[key].append(min(abs(float(wrap(value - g))) for g in ghosts))
        if seen % 1024 == 0:
            print(f"  {seen} tables, {len(obs_rows)} with a label, {time.time() - t0:.0f} s", flush=True)
    quality = {key: {"labeled_tables": int(np.isfinite(labels[key]).sum()),
                     "share_within_0.3deg_of_ghost": float(np.mean(np.degrees(ghost_gap[key]) < 0.3)),
                     "median_gap_to_ghost_deg": float(np.median(np.degrees(ghost_gap[key])))} for key in labels}
    return {"obs": np.array(obs_rows, dtype=np.float32), "labels": {k: np.array(v) for k, v in labels.items()},
            "quality": quality, "tables": seen}


def reflect(obs: np.ndarray, offsets: np.ndarray, numbered: int) -> tuple[np.ndarray, np.ndarray]:
    """The four reflections of the table; each flip of an axis mirrors the offset."""
    xs = [6 * j for j in range(numbered + 1)]
    ys = [6 * j + 1 for j in range(numbered + 1)]
    out_obs, out_off = [], []
    for fx in (False, True):
        for fy in (False, True):
            o = obs.copy()
            if fx:
                o[:, xs] = 1.0 - o[:, xs]
            if fy:
                o[:, ys] = 1.0 - o[:, ys]
            out_obs.append(o)
            out_off.append(offsets * (-1.0 if fx != fy else 1.0))
    return np.concatenate(out_obs), np.concatenate(out_off)


class Student(nn.Module):
    """Offset around the cue-to-target line: sector classification plus a residual inside the sector.

    The target is the nearest legal ball (as for "hit straight"); its block is moved to the front of the
    observation, so the network always sees the target in the same place (in N3 it already is).
    """

    def __init__(self, obs_dim: int, numbered: int, length: float, width: float, intensity: float,
                 sectors: int = 128, hidden: int = 256, frequencies: int = 6) -> None:
        super().__init__()
        self.numbered = numbered
        self.length = length
        self.width = width
        self.intensity = intensity
        self.sectors = sectors
        self.sector_width = 2 * HALF / sectors
        self.register_buffer("centres", torch.linspace(-HALF + self.sector_width / 2, HALF - self.sector_width / 2, sectors))
        self.register_buffer("frequencies", (2.0 ** torch.arange(frequencies)) * math.pi)
        width_in = obs_dim * (1 + 2 * frequencies)
        self.body = nn.Sequential(nn.Linear(width_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())
        self.logits = nn.Linear(hidden, sectors)
        self.residual = nn.Linear(hidden, sectors)

    def target(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Index of the nearest legal ball and the direction to it (the rule of DirectHit)."""
        b = obs.shape[0]
        n = self.numbered
        balls = obs[:, : n * 6].reshape(b, n, 6)
        cue = obs[:, n * 6 : n * 6 + 2]
        open_table = obs[:, n * 6 + 3] > 0.5
        on = balls[:, :, 2] > 0.5
        mine = balls[:, :, 3] > 0.5
        black = balls[:, :, 5] > 0.5
        legal = on & (mine | (open_table.unsqueeze(1) & ~black))
        legal = torch.where(~legal.any(dim=1, keepdim=True), on, legal)
        dx = (balls[:, :, 0] - cue[:, 0:1]) * self.length
        dy = (balls[:, :, 1] - cue[:, 1:2]) * self.width
        dist = torch.where(legal, torch.sqrt(dx * dx + dy * dy), torch.full_like(dx, 1e9))
        k = torch.argmin(dist, dim=1, keepdim=True)
        return k, torch.atan2(torch.gather(dy, 1, k), torch.gather(dx, 1, k))

    def reorder(self, obs: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        n = self.numbered
        slots = torch.arange(n, device=obs.device).unsqueeze(0).expand(b, n)
        order = torch.argsort(torch.where(slots == k, torch.full_like(slots, -1), slots), dim=1)
        balls = obs[:, : n * 6].reshape(b, n, 6)
        balls = torch.gather(balls, 1, order.unsqueeze(2).expand(b, n, 6))
        return torch.cat([balls.reshape(b, n * 6), obs[:, n * 6 :]], 1)

    def heads(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = obs.unsqueeze(-1) * self.frequencies
        h = self.body(torch.cat([obs, torch.sin(z).flatten(1), torch.cos(z).flatten(1)], 1))
        return self.logits(h), torch.tanh(self.residual(h)) * (self.sector_width / 2)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        k, direct = self.target(obs)
        logits, residual = self.heads(self.reorder(obs, k))
        best = torch.argmax(logits, 1, keepdim=True)
        offset = self.centres[best.squeeze(1)].unsqueeze(1) + torch.gather(residual, 1, best)
        return torch.cat([direct + offset, torch.full_like(direct, self.intensity)], 1)


def train(student: Student, obs: np.ndarray, offsets: np.ndarray, epochs: int, seed: int) -> None:
    torch.manual_seed(seed)
    x = torch.tensor(obs)
    y = torch.tensor(offsets, dtype=torch.float32)
    k = torch.clamp(((y + HALF) / student.sector_width).long(), 0, student.sectors - 1)
    r = y - student.centres[k]
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(x)
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, 256):
            idx = perm[start : start + 256]
            logits, residual = student.heads(x[idx])
            loss = nn.functional.cross_entropy(logits, k[idx]) + 50.0 * nn.functional.smooth_l1_loss(
                torch.gather(residual, 1, k[idx].unsqueeze(1)).squeeze(1), r[idx], beta=0.002)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="N3")
    parser.add_argument("--tables", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    config = level_config(args.level)
    numbered = config.balls.total - 1

    cache = args.out / f"labels_{args.level}_{args.tables}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        obs, labels, quality = data["obs"], data["labels"].item(), data["quality"].item()
    else:
        t0 = time.time()
        found = label_tables(args.level, args.tables)
        obs, labels, quality = found["obs"], found["labels"], found["quality"]
        np.savez(cache, obs=obs, labels=labels, quality=quality)
        print(f"labels: {len(obs)} tables in {time.time() - t0:.0f} s", flush=True)
    print(json.dumps(quality, indent=2), flush=True)

    report = {"level": args.level, "tables_with_a_label": int(len(obs)), "label_quality": quality,
              "direct_hit": {}, "students": {}}
    baselines = {}
    for key, intensity in list(INTENSITY.items()) + [("100", 1.0)]:
        direct = DirectHit(numbered, config.table.length, config.table.width, intensity)
        path = args.out / f"direct_{key}.pt"
        torch.jit.save(torch.jit.script(direct), str(path))
        rate = evaluate(TorchScriptPolicy(str(path)), config, seed=TEST_SEED, episodes=args.episodes).pot_rate
        geometric = analyse(str(path), args.level, TEST_SEED, 12).get("geometric_shots_0.3deg")
        baselines[key] = rate
        report["direct_hit"][key] = {"intensity": intensity, "pocketing": rate, "geometric_shots": geometric}
        print(f"direct hit @ {intensity}: {rate:.1%}, geometric {geometric:.2f}", flush=True)
    for name in TEACHERS:
        offsets = labels[name]
        keep = np.isfinite(offsets)
        intensity_key = name.split("_")[1]
        intensity = INTENSITY[intensity_key]
        o, y = reflect(obs[keep], offsets[keep], numbered)
        rows = []
        for seed in range(args.seeds):
            t0 = time.time()
            student = Student(obs.shape[1], numbered, config.table.length, config.table.width, intensity)
            train(student, o, y, args.epochs, seed)
            student.eval()
            path = args.out / f"{args.level}_{name}_s{seed}.pt"
            torch.jit.save(torch.jit.script(student), str(path))
            rate = evaluate(TorchScriptPolicy(str(path)), config, seed=TEST_SEED, episodes=args.episodes).pot_rate
            aim = analyse(str(path), args.level, TEST_SEED, 12)
            gain = 100 * (rate - baselines[intensity_key])
            rows.append({"seed": seed, "pocketing": rate, "gain_pp": gain,
                         "over_full_power_pp": 100 * (rate - baselines["100"]),
                         "geometric_shots": aim.get("geometric_shots_0.3deg"),
                         "median_to_nearest_ghost_deg": aim.get("median_to_nearest_ghost_deg")})
            print(f"{name:12s} seed {seed}: labels {int(keep.sum())} x4, pocketing {rate:.1%}, gain {gain:+.1f} pp, "
                  f"geometric {aim.get('geometric_shots_0.3deg'):.2f} ({time.time() - t0:.0f} s)", flush=True)
        report["students"][name] = {"labels": int(keep.sum()), "intensity": intensity, "runs": rows,
                                    "gain_pp_mean": float(np.mean([r["gain_pp"] for r in rows])),
                                    "gain_pp_sd": float(np.std([r["gain_pp"] for r in rows], ddof=1)) if len(rows) > 1 else 0.0,
                                    "geometric_mean": float(np.mean([r["geometric_shots"] for r in rows]))}
        (args.out / f"teacher_ablation_{args.level}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
