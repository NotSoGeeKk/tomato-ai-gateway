import os

# Must be set before tomato.config is imported anywhere.
os.environ.update(
    {
        "DATABASE_URL": os.environ.get(
            "TEST_DATABASE_URL", "postgresql://tomato@localhost:5433/tomato_test"
        ),
        "REDIS_URL": os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15"),
        "ENABLE_EVAL_HOOKS": "true",
        "MOCK_LATENCY_MS": "0",
        "MOCK_TOKEN_DELAY_MS": "0",
    }
)
# Default: hermetic (mock providers only). RUN_LIVE=1 uses the real keys from .env and no
# mocks; run it as `RUN_LIVE=1 uv run pytest tests/test_live.py`.
LIVE = os.environ.get("RUN_LIVE") == "1"
if LIVE:
    os.environ["MOCK_PROVIDERS"] = ""
else:
    os.environ.update(
        {
            "MOCK_PROVIDERS": "mock-a,mock-b",
            "GROQ_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "GEMINI_API_KEY": "",
        }
    )

import httpx  # noqa: E402
import pytest  # noqa: E402

from scripts.migrate import migrate  # noqa: E402
from tomato.config import get_settings  # noqa: E402
from tomato.gateway.app import app as gateway_app  # noqa: E402
from tomato.resources import close_all  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
async def _db():
    await migrate(get_settings().database_url)
    yield
    await close_all()


@pytest.fixture
async def gateway():
    transport = httpx.ASGITransport(app=gateway_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
        yield client


@pytest.fixture
async def team_key(gateway) -> str:
    r = await gateway.post("/api/eval/team", json={})
    assert r.status_code == 200, r.text
    return r.json()["api_key"]


@pytest.fixture
def auth(team_key) -> dict[str, str]:
    return {"Authorization": f"Bearer {team_key}"}


def pytest_collection_modifyitems(config, items):
    for item in items:
        is_live = "test_live" in item.nodeid
        if is_live and not LIVE:
            item.add_marker(pytest.mark.skip(reason="live test: set RUN_LIVE=1"))
        elif LIVE and not is_live:
            item.add_marker(pytest.mark.skip(reason="hermetic test: run without RUN_LIVE"))
