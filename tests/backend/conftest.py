from __future__ import annotations

import pytest
from backend_helpers import ENGINE_KINDS


@pytest.fixture(params=ENGINE_KINDS)
def engine_kind(request) -> str:
    return request.param
