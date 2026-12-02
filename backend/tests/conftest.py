import os
from pathlib import Path
import sys

import httpx
import pytest
import pytest_asyncio
from starlette.testclient import TestClient

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8001")
API_URL = f"{BACKEND_URL}/api"


def api_url(path: str = "") -> str:
    return f"{API_URL}{path}"


@pytest.fixture(scope="session")
def backend_url() -> str:
    return BACKEND_URL


@pytest.fixture
def client():
    with httpx.Client(base_url=API_URL, timeout=30.0) as c:
        yield c


@pytest_asyncio.fixture
async def aclient():
    async with httpx.AsyncClient(base_url=API_URL, timeout=30.0) as c:
        yield c


# --- app-specific fixtures below this line ---
sys.path.insert(0, str(Path(__file__).parent.parent))
from server import app

@pytest.fixture(scope="session")
def test_client():
    with TestClient(app) as c:
        yield c
