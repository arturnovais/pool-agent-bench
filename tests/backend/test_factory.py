from __future__ import annotations

import pytest
from backend_helpers import ENGINE_KINDS, build_config

from pool.backend.engine.contract import PhysicsEngine
from pool.backend.engine.factory import build_engine


@pytest.mark.parametrize("kind", ENGINE_KINDS)
def test_every_kind_resolves_to_something_that_honours_the_contract(kind):
    engine = build_engine(build_config(engine__kind=kind))
    assert isinstance(engine, PhysicsEngine)


@pytest.mark.parametrize("kind", ENGINE_KINDS)
def test_the_resolved_engine_matches_the_configured_kind(kind):
    engine = build_engine(build_config(engine__kind=kind))
    assert type(engine).__name__.lower().startswith(kind)


def test_an_unknown_kind_is_refused_by_the_schema():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        build_config(engine__kind="cuda")


def test_the_factory_still_guards_against_an_unknown_kind():
    config = build_config()
    broken = config.model_copy(update={"engine": config.engine.model_copy()})
    object.__setattr__(broken.engine, "kind", "gpu")
    with pytest.raises(ValueError) as error:
        build_engine(broken)
    assert "unknown engine.kind" in str(error.value)


@pytest.mark.parametrize("kind", ENGINE_KINDS)
def test_switching_engines_is_only_a_configuration_change(kind):
    engine = build_engine(build_config(engine__kind=kind, execution__batch_size=2))
    state = engine.rack(seed=0)
    assert state.batch_size == 2
