"""Configuration: YAML files composed through `base:` and validated with Pydantic."""

from pool.config.load import (
    ConfigError,
    effective,
    from_dotlist,
    from_effective,
    load,
    merge,
    read_yaml,
    write_effective,
)
from pool.config.schema import (
    SCHEMA_VERSION,
    Balls,
    Config,
    Engine,
    Execution,
    Extractor,
    Match,
    Physics,
    Table,
)

__all__ = [
    "SCHEMA_VERSION",
    "Balls",
    "Config",
    "ConfigError",
    "Engine",
    "Execution",
    "Extractor",
    "Match",
    "Physics",
    "Table",
    "effective",
    "from_dotlist",
    "from_effective",
    "load",
    "merge",
    "read_yaml",
    "write_effective",
]
