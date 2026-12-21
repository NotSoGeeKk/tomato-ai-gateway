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
        "TRACE_STREAM": "tomato:traces:test",
        "CACHE_EMBEDDING_PROVIDER": "local",  # hermetic embeddings
        "ADMIN_TOKEN": "test-admin-token",
        "WORKER_SECRET": "test-worker-secret",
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
from tomato.control.app import app as control_app  # noqa: E402
from tomato.gateway.app import app as gateway_app  # noqa: E402
from tomato.resources import close_all, redis_client  # noqa: E402
from tomato.worker.app import app as worker_app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
async def _db():
    await migrate(get_settings().database_url)
    redis = await redis_client.get()
    await redis.delete(get_settings().trace_stream)
    yield
    await close_all()


def _client(app, base: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base)


@pytest.fixture
async def control():
    async with _client(control_app, "http://cp") as client:
        yield client


@pytest.fixture
async def worker():
    async with _client(worker_app, "http://wk") as client:
        yield client


ADMIN = {"Authorization": "Bearer test-admin-token"}
WORKER = {"Authorization": "Bearer test-worker-secret"}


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


@pytest.fixture(autouse=True)
async def _fresh_resilience_state(monkeypatch):
    """Each test starts with closed breakers, no latency stats, no cached routes, and
    near-instant backoff (timing-sensitive tests override these explicitly)."""
    from tomato.gateway import breaker
    from tomato.gateway.routes import invalidate_routes

    s = get_settings()
    monkeypatch.setattr(s, "retry_backoff_base_ms", 1)
    monkeypatch.setattr(s, "retry_backoff_max_ms", 5)
    monkeypatch.setattr(s, "cb_state_cache_s", 0.0)
    # The semantic cache is off unless a test opts in (tests/test_cache.py): other tests
    # repeat prompts on purpose and must reach providers.
    monkeypatch.setattr(s, "cache_enabled", False)
    await breaker.reset()
    invalidate_routes()
    yield
