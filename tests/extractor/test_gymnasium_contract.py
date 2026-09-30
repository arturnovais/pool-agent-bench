from __future__ import annotations

import numpy as np
import pytest
from extractor_helpers import make_env
from gymnasium import spaces
from gymnasium.vector import VectorEnv
from gymnasium.vector.vector_env import AutoresetMode


def random_actions(env, rng) -> np.ndarray:
    return np.stack(
        [rng.uniform(-np.pi, np.pi, env.num_envs), rng.uniform(0.2, 1.0, env.num_envs)],
        axis=1,
    )


def test_the_environment_is_a_gymnasium_vector_env(kind):
    assert isinstance(make_env(engine__kind=kind), VectorEnv)


def test_the_autoreset_mode_is_declared(kind):
    env = make_env(engine__kind=kind)
    assert env.metadata["autoreset_mode"] is AutoresetMode.NEXT_STEP


def test_the_spaces_are_declared_and_batched(kind):
    env = make_env(engine__kind=kind, execution__batch_size=5)
    assert isinstance(env.single_observation_space, spaces.Box)
    assert isinstance(env.single_action_space, spaces.Box)
    assert env.observation_space.shape == (5, *env.single_observation_space.shape)
    assert env.action_space.shape == (5, 2)


def test_the_action_space_carries_the_units(kind):
    env = make_env(engine__kind=kind)
    assert np.allclose(env.single_action_space.low, [-np.pi, 0.0])
    assert np.allclose(env.single_action_space.high, [np.pi, 1.0])


def test_observations_belong_to_the_declared_space(kind):
    env = make_env(engine__kind=kind, execution__batch_size=4)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    rng = np.random.default_rng(0)
    for _ in range(5):
        obs, *_ = env.step(random_actions(env, rng))
        assert env.observation_space.contains(obs)


def test_a_finished_table_resets_only_on_the_next_step(kind):
    env = make_env(engine__kind=kind, execution__batch_size=6)
    env.reset(seed=0)
    rng = np.random.default_rng(3)
    for _ in range(200):
        obs, _, terminated, truncated, info = env.step(random_actions(env, rng))
        finished = terminated | truncated
        if finished.any():
            table_idx = int(np.flatnonzero(finished)[0])
            before_value = obs[table_idx].copy()
            after_state, reward, term2, trunc2, info2 = env.step(random_actions(env, rng))
            assert info2["autoreset"][table_idx], "the table should reset on the next step"
            assert not term2[table_idx] and (not trunc2[table_idx])
            assert reward[table_idx] == 0.0, "the reset step earns no reward"
            assert not np.array_equal(before_value, after_state[table_idx]), (
                "the table should have been re-racked"
            )
            assert env.matches[table_idx].winner is None and (not env.matches[table_idx].history)
            return
    pytest.fail("no match ended within 200 shots")


def test_only_the_finished_table_restarts(kind):
    env = make_env(engine__kind=kind, execution__batch_size=6)
    env.reset(seed=0)
    rng = np.random.default_rng(3)
    for _ in range(200):
        _, _, terminated, truncated, _ = env.step(random_actions(env, rng))
        finished = terminated | truncated
        if finished.any():
            others_ = np.flatnonzero(~finished)
            before_value = [len(env.matches[t].history) for t in others_]
            env.step(random_actions(env, rng))
            after_state = [len(env.matches[t].history) for t in others_]
            assert all((d == a + 1 for a, d in zip(before_value, after_state))), (
                "the others kept playing"
            )
            for t in np.flatnonzero(finished):
                assert not env.matches[t].history, "only the finished one was reset"
            return
    pytest.fail("no match ended within 200 shots")


def test_terminated_comes_from_the_rules(kind):
    env = make_env(engine__kind=kind, execution__batch_size=4)
    env.reset(seed=0)
    rng = np.random.default_rng(3)
    for _ in range(200):
        _, _, terminated, _, _ = env.step(random_actions(env, rng))
        if terminated.any():
            table_idx = int(np.flatnonzero(terminated)[0])
            assert env.matches[table_idx].over
            assert env.matches[table_idx].winner in (0, 1)
            return
    pytest.fail("no match ended within 200 shots")


def test_truncated_comes_from_the_episode_cap(kind):
    env = make_env(engine__kind=kind, execution__batch_size=2, extractor__max_shots_per_episode=3)
    env.reset(seed=0)
    rng = np.random.default_rng(9)
    for step_index in range(3):
        _, _, terminated, truncated, _ = env.step(random_actions(env, rng))
        if terminated.any():
            pytest.skip("the match ended before the cap; the case does not apply to this seed")
    assert truncated.all(), "the episode cap must cut at the third step"


def test_the_shot_truncation_is_not_the_episode_truncation(kind):
    env = make_env(engine__kind=kind, execution__batch_size=2)
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(np.array([[0.4, 0.8], [-1.1, 0.6]]))
    assert "shot_truncated" in info
    assert info["shot_truncated"].shape == truncated.shape
    assert not info["shot_truncated"].any(), "these shots end on their own"


@pytest.mark.parametrize("batch", [1, 8])
def test_the_same_seed_and_actions_give_the_same_episode(kind, batch):

    def run_():
        env = make_env(engine__kind=kind, execution__batch_size=batch)
        obs, _ = env.reset(seed=1234)
        rng = np.random.default_rng(7)
        trail = [obs.copy()]
        for _ in range(25):
            obs, reward, term, trunc, _ = env.step(random_actions(env, rng))
            trail.append(obs.copy())
            trail.append(np.array([reward, term, trunc], dtype=np.float64))
        return [t.tobytes() for t in trail]

    assert run_() == run_()


def test_one_table_alone_matches_the_same_table_inside_a_batch(kind):
    actions_batch = np.array([[0.4, 0.8], [-1.1, 0.55], [2.2, 0.9], [0.05, 0.35]])
    alone = make_env(engine__kind=kind, execution__batch_size=1)
    alone.reset(seed=0)
    batched = make_env(engine__kind=kind, execution__batch_size=4)
    batched.reset(seed=0)
    for angle, power in actions_batch:
        alone.step(np.array([[angle, power]]))
        batched.step(np.tile([angle, power], (4, 1)))
    assert np.allclose(alone.state.position[0], batched.state.position[0])
