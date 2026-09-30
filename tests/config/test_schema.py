from __future__ import annotations

import pytest
from pydantic import ValidationError

from pool.config import SCHEMA_VERSION, Balls, Config, Physics, Table


def test_defaults_form_a_valid_config():
    config = Config()
    assert config.schema_version == SCHEMA_VERSION
    assert config.balls.total == 16
    assert config.engine.kind == "reference"


def test_config_is_frozen():
    config = Config()
    with pytest.raises(ValidationError):
        config.engine.kind = "optimized"


def test_unknown_key_is_an_error_not_a_silent_ignore():
    with pytest.raises(ValidationError) as error:
        Config.model_validate({"table": {"lenght": 2.5}})
    assert "lenght" in str(error.value)


@pytest.mark.parametrize(
    "field_name, field_value",
    [
        ("length", 0.0),
        ("length", -1.0),
        ("width", -0.5),
        ("pocket_radius", 0.0),
        ("cushion_restitution", 0.0),
        ("cushion_restitution", 1.5),
    ],
)
def test_table_rejects_impossible_values(field_name, field_value):
    with pytest.raises(ValidationError) as error:
        Table(**{field_name: field_value})
    assert field_name in str(error.value)


@pytest.mark.parametrize("field_value", [0, -3])
def test_balls_need_at_least_one_per_group(field_value):
    with pytest.raises(ValidationError):
        Balls(per_group=field_value)


def test_ball_count_derives_from_group_size():
    assert Balls(per_group=7).numbered == 14
    assert Balls(per_group=7).total == 16
    assert Balls(per_group=1).total == 4


@pytest.mark.parametrize("numbered_, rows_", [(2, 2), (6, 3), (14, 5), (20, 6)])
def test_rack_rows_grow_with_the_triangle(numbered_, rows_):
    assert Balls(per_group=numbered_ // 2).rack_rows == rows_


def test_pocket_smaller_than_ball_is_refused_with_a_readable_message():
    with pytest.raises(ValidationError) as error:
        Config.model_validate({"table": {"pocket_radius": 0.01}, "balls": {"radius": 0.03}})
    message = str(error.value)
    assert "pocket_radius" in message
    assert "balls.radius" in message
    assert "no ball can fall" in message


def test_big_pocket_is_allowed():
    config = Config.model_validate({"table": {"pocket_radius": 0.2}})
    assert config.table.pocket_radius == 0.2


def test_rack_that_does_not_fit_in_the_width_is_refused():
    with pytest.raises(ValidationError) as error:
        Config.model_validate({"table": {"width": 0.2}})
    assert "wide" in str(error.value)


def test_rack_that_does_not_fit_in_the_length_is_refused():
    with pytest.raises(ValidationError) as error:
        Config.model_validate({"table": {"length": 0.3, "width": 3.0}})
    assert "long" in str(error.value)


def test_a_smaller_table_works_with_fewer_balls():
    config = Config.model_validate(
        {"table": {"length": 1.0, "width": 0.5}, "balls": {"per_group": 1}}
    )
    assert config.balls.total == 4


def test_precision_is_restricted_to_the_two_supported_values():
    with pytest.raises(ValidationError):
        Physics(precision="float16")
    assert Physics(precision="float32").precision == "float32"


def test_physics_defaults_to_float64():
    assert Physics().precision == "float64"


def test_shot_time_limit_must_be_positive():
    with pytest.raises(ValidationError):
        Physics(shot_time_limit=0.0)


def test_engine_kind_is_restricted():
    with pytest.raises(ValidationError):
        Config.model_validate({"engine": {"kind": "gpu"}})


def test_batch_size_of_one_is_valid():
    assert Config.model_validate({"execution": {"batch_size": 1}}).execution.batch_size == 1


def test_batch_size_zero_is_refused():
    with pytest.raises(ValidationError):
        Config.model_validate({"execution": {"batch_size": 0}})


def test_no_screen_dimension_leaks_into_physics_or_table():
    physical = set(Table.model_fields) | set(Physics.model_fields) | set(Balls.model_fields)
    suspects = {
        "window_width",
        "window_height",
        "fullscreen",
        "target_fps",
        "playback_speed",
    }
    assert not physical & suspects
