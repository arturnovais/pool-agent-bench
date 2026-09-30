from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from pool.config import (
    Config,
    ConfigError,
    effective,
    from_dotlist,
    load,
    merge,
    read_yaml,
    write_effective,
)

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"


def test_merge_descends_into_nested_maps():
    a = {"table": {"length": 2.54, "width": 1.27}, "engine": {"kind": "reference"}}
    b = {"table": {"width": 1.0}}
    assert merge(a, b) == {
        "table": {"length": 2.54, "width": 1.0},
        "engine": {"kind": "reference"},
    }


def test_merge_replaces_lists_instead_of_concatenating():
    assert merge({"x": [1, 2, 3]}, {"x": [9]}) == {"x": [9]}


def test_merge_does_not_mutate_the_inputs():
    a = {"table": {"width": 1.27}}
    b = {"table": {"width": 1.0}}
    merge(a, b)
    assert a == {"table": {"width": 1.27}}
    assert b == {"table": {"width": 1.0}}


def test_dotlist_builds_nested_dicts():
    assert from_dotlist(["engine.kind=optimized"]) == {"engine": {"kind": "optimized"}}


def test_dotlist_types_values_through_yaml():
    out = from_dotlist(["physics.fastmath=false", "table.width=1.0", "execution.seed=7"])
    assert out["physics"]["fastmath"] is False
    assert isinstance(out["table"]["width"], float)
    assert out["execution"]["seed"] == 7


def test_dotlist_merges_siblings():
    out = from_dotlist(["table.width=1.0", "table.length=2.0"])
    assert out == {"table": {"width": 1.0, "length": 2.0}}


def test_dotlist_without_equals_is_an_error():
    with pytest.raises(ConfigError) as error:
        from_dotlist(["engine.kind"])
    assert "key.subkey=value" in str(error.value)


def test_missing_file_says_which_one(tmp_path):
    with pytest.raises(ConfigError) as error:
        read_yaml(tmp_path / "does-not-exist.yaml")
    assert "does-not-exist.yaml" in str(error.value)


def test_empty_file_is_an_empty_map(tmp_path):
    is_empty = tmp_path / "vazio.yaml"
    is_empty.write_text("", encoding="utf-8")
    assert read_yaml(is_empty) == {}


def test_file_with_a_list_at_the_top_is_refused(tmp_path):
    items_ = tmp_path / "lista.yaml"
    items_.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError) as error:
        read_yaml(items_)
    assert "mapping at the top level" in str(error.value)


def _write(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_later_files_override_earlier_ones(tmp_path):
    _write(tmp_path / "a.yaml", {"table": {"width": 1.27}})
    _write(tmp_path / "b.yaml", {"table": {"width": 1.0}})
    config = load(tmp_path / "a.yaml", tmp_path / "b.yaml", root=tmp_path)
    assert config.table.width == 1.0


def test_base_key_composes_without_duplicating(tmp_path):
    _write(tmp_path / "table.yaml", {"table": {"width": 1.27, "length": 2.54}})
    _write(tmp_path / "exp.yaml", {"base": ["table"], "table": {"width": 1.0}})
    config = load(tmp_path / "exp.yaml", root=tmp_path)
    assert config.table.width == 1.0
    assert config.table.length == 2.54, "what was not overridden comes from the base"


def test_base_accepts_a_bare_string(tmp_path):
    _write(tmp_path / "table.yaml", {"table": {"width": 1.0}})
    _write(tmp_path / "exp.yaml", {"base": "table"})
    assert load(tmp_path / "exp.yaml", root=tmp_path).table.width == 1.0


def test_base_finds_a_sibling_before_the_root(tmp_path):
    _write(tmp_path / "default.yaml", {"table": {"width": 1.27}})
    _write(tmp_path / "experiments" / "default.yaml", {"table": {"width": 0.9}})
    _write(tmp_path / "experiments" / "exp.yaml", {"base": ["default"]})
    config = load(tmp_path / "experiments" / "exp.yaml", root=tmp_path)
    assert config.table.width == 0.9


def test_base_falls_back_to_the_root(tmp_path):
    _write(tmp_path / "table.yaml", {"table": {"width": 1.27}})
    _write(tmp_path / "experiments" / "exp.yaml", {"base": ["table"]})
    assert load(tmp_path / "experiments" / "exp.yaml", root=tmp_path).table.width == 1.27


def test_base_chain_is_resolved_depth_first(tmp_path):
    _write(tmp_path / "a.yaml", {"table": {"width": 1.0, "length": 2.0}})
    _write(tmp_path / "b.yaml", {"base": ["a"], "table": {"width": 1.1}})
    _write(tmp_path / "c.yaml", {"base": ["b"], "table": {"length": 2.2}})
    config = load(tmp_path / "c.yaml", root=tmp_path)
    assert (config.table.width, config.table.length) == (1.1, 2.2)


def test_base_cycle_is_reported(tmp_path):
    _write(tmp_path / "a.yaml", {"base": ["b"]})
    _write(tmp_path / "b.yaml", {"base": ["a"]})
    with pytest.raises(ConfigError) as error:
        load(tmp_path / "a.yaml", root=tmp_path)
    assert "cycle" in str(error.value)


def test_missing_base_says_where_it_looked(tmp_path):
    _write(tmp_path / "exp.yaml", {"base": ["nonexistent"]})
    with pytest.raises(ConfigError) as error:
        load(tmp_path / "exp.yaml", root=tmp_path)
    assert "nonexistent" in str(error.value)
    assert "Looked in" in str(error.value)


def test_overrides_win_over_every_file(tmp_path):
    _write(tmp_path / "a.yaml", {"engine": {"kind": "reference"}})
    config = load(tmp_path / "a.yaml", root=tmp_path, overrides=["engine.kind=optimized"])
    assert config.engine.kind == "optimized"


def test_effective_round_trips_through_yaml(tmp_path):
    original = load(CONFIG_ROOT / "experiments" / "default.yaml", root=CONFIG_ROOT)
    dest_path = write_effective(original, tmp_path / "run" / "effective.yaml")
    assert dest_path.exists()
    reloaded = Config.model_validate(yaml.safe_load(dest_path.read_text(encoding="utf-8")))
    assert reloaded == original


def test_effective_includes_the_schema_version():
    assert "schema_version" in effective(Config())


def test_write_effective_creates_the_directory(tmp_path):
    dest_path = write_effective(Config(), tmp_path / "a" / "b" / "c.yaml")
    assert dest_path.exists()


def test_the_project_config_loads():
    config = load(CONFIG_ROOT / "experiments" / "default.yaml", root=CONFIG_ROOT)
    assert config.balls.total == 16
    assert config.table.length > config.table.width


def test_a_level_loads_and_differs_from_the_default():
    default = load(CONFIG_ROOT / "experiments" / "default.yaml", root=CONFIG_ROOT)
    easy = load(CONFIG_ROOT / "levels" / "N1.yaml", root=CONFIG_ROOT)
    assert easy.table.pocket_radius > default.table.pocket_radius
    assert easy.balls.total < default.balls.total
    assert easy.table.length == default.table.length


def test_two_configs_are_independent():
    a = load(CONFIG_ROOT / "experiments" / "default.yaml", root=CONFIG_ROOT)
    b = load(
        CONFIG_ROOT / "experiments" / "default.yaml",
        root=CONFIG_ROOT,
        overrides=["execution.seed=99"],
    )
    assert a.execution.seed == 0
    assert b.execution.seed == 99
