from __future__ import annotations

import pytest
from extractor_helpers import ENGINE_KINDS


@pytest.fixture(params=ENGINE_KINDS)
def kind(request) -> str:
    return request.param
