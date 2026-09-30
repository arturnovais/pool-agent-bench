from __future__ import annotations

import math

import numpy as np
import pytest
from extractor_helpers import ENGINE_KINDS, make_env

from pool.extractor import REWARDS, build_reward
from pool.extractor.env import PoolEnv
from pool.policy import UniformPolicy


def actions(env: PoolEnv, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack(
        [
            rng.uniform(-math.pi, math.pi, env.num_envs),
            rng.uniform(0.1, 1.0, env.num_envs),
        ],
        axis=1,
    )


def test_reset_returns_an_observation_per_table(kind):
    env = make_env(engine__kind=kind, execution__batch_size=4)
    obs, info = env.reset()
    assert obs.shape == (4, *env.single_observation_space.shape)
    assert "seed" in info


def test_step_returns_the_five_pieces(kind):
    env = make_env(engine__kind=kind, execution__batch_size=3)
    env.reset()
    obs, reward, terminated, truncated, info = env.step(actions(env))
    assert obs.shape == (3, *env.single_observation_space.shape)
    assert reward.shape == (3,)
    assert terminated.shape == (3,) and truncated.shape == (3,)
    assert set(info) >= {"shot", "shot_truncated", "duration", "events"}


def test_a_step_is_a_shot_not_a_tick(kind):
    env = make_env(engine__kind=kind)
    env.reset()
    _, _, _, _, info = env.step(actions(env))
    assert np.all(info["duration"] >= 0)
    assert not np.any(env.state.velocity)


def test_step_refuses_the_wrong_action_shape(kind):
    env = make_env(engine__kind=kind, execution__batch_size=2)
    env.reset()
    with pytest.raises(ValueError) as error:
        env.step(np.zeros((3, 2)))
    assert "(2, 2)" in str(error.value)


def test_step_refuses_an_angle_in_degrees(kind):
    env = make_env(engine__kind=kind)
    env.reset()
    with pytest.raises(ValueError) as error:
        env.step(np.array([[180.0, 0.5]]))
    assert "radians" in str(error.value)


def test_positions_are_normalised_by_the_table(kind):
    env = make_env(engine__kind=kind)
    obs, _ = env.reset()
    assert np.all(obs[..., :2] >= 0.0) and np.all(obs[..., :2] <= 1.0)


def test_the_slot_is_the_ball_number(kind):
    from pool.extractor.observation import BALL_FEATURES

    env = make_env(engine__kind=kind)
    obs, _ = env.reset()
    scale = np.array([env.config.table.length, env.config.table.width])
    for number in range(1, env.config.balls.total):
        base = (number - 1) * BALL_FEATURES
        expected_ = env.state.position[0, number] / scale
        assert np.allclose(obs[0, base : base + 2], expected_)


def test_observation_size_follows_the_ball_count():
    from pool.extractor.observation import observation_size

    for per_group in (1, 3, 7):
        env = make_env(balls__per_group=per_group)
        assert env.single_observation_space.shape == (observation_size(env.config),)


def test_reward_is_chosen_by_configuration(kind):
    zero = make_env(engine__kind=kind, extractor__reward="zero")
    travel = make_env(engine__kind=kind, extractor__reward="travel")
    zero.reset()
    travel.reset()
    action = actions(zero)
    assert np.all(zero.step(action)[1] == 0.0)
    assert np.any(travel.step(action)[1] > 0.0)


def test_an_unknown_reward_says_which_ones_exist():
    with pytest.raises(ValueError) as error:
        build_reward("nonexistent")
    assert "travel" in str(error.value) and "zero" in str(error.value)


@pytest.mark.parametrize("name", sorted(REWARDS))
def test_every_registered_reward_returns_one_value_per_table(name):
    env = make_env(extractor__reward=name, execution__batch_size=3)
    env.reset()
    reward = env.step(actions(env))[1]
    assert reward.shape == (3,)
    assert np.all(np.isfinite(reward))


def test_reset_advances_the_seed_so_episodes_differ(kind):
    env = make_env(engine__kind=kind)
    first, _ = env.reset()
    second, _ = env.reset()
    assert not np.array_equal(first, second)


def test_reset_with_an_explicit_seed_repeats(kind):
    env = make_env(engine__kind=kind)
    assert np.array_equal(env.reset(seed=9)[0], env.reset(seed=9)[0])


def test_nothing_terminates_without_rules(kind):
    env = make_env(engine__kind=kind)
    env.reset()
    _, _, terminated, truncated, _ = env.step(actions(env))
    assert not np.any(terminated) and (not np.any(truncated))


def test_shot_truncation_is_not_episode_truncation(kind):
    env = make_env(engine__kind=kind, physics__shot_time_limit=0.01)
    env.reset()
    _, _, _, truncated, info = env.step(np.array([[0.0, 1.0]]))
    assert np.all(info["shot_truncated"])
    assert not np.any(truncated)


def test_the_same_actions_give_the_same_result_on_both_engines():
    exits = []
    for kind in ENGINE_KINDS:
        env = make_env(engine__kind=kind, execution__batch_size=4, extractor__reward="travel")
        env.reset(seed=3)
        exits.append(env.step(actions(env))[:2])
    assert np.allclose(exits[0][0], exits[1][0])
    assert np.allclose(exits[0][1], exits[1][1])


def test_single_player_mode_never_passes_the_turn():
    env = make_env(
        extractor__single_player=True,
        balls__initial_layout="scattered",
        execution__batch_size=8,
    )
    agent = UniformPolicy()
    observation, _ = env.reset(seed=17)
    for _ in range(40):
        observation, *_ = env.step(agent.act(observation))
        assert all(m.turn == 0 for m in env.matches), "the turn passed in single-player mode"


def test_two_player_mode_keeps_passing_the_turn():
    env = make_env(balls__initial_layout="scattered", execution__batch_size=8)
    agent = UniformPolicy()
    observation, _ = env.reset(seed=17)
    passed = False
    for _ in range(40):
        observation, *_ = env.step(agent.act(observation))
        passed |= any(m.turn == 1 for m in env.matches)
    assert passed, "the turn never passed in a two-player match"
