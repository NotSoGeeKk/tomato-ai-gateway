from tomato.catalog import ModelSpec
from tomato.gateway.chat import parse_chaos
from tomato.gateway.router import build_chain
from tomato.keys import generate_key, hash_key

MODELS = [
    ModelSpec("groq", "big", 0.59, 0.79, quality=80),
    ModelSpec("groq", "small", 0.05, 0.08, quality=55),
    ModelSpec("gemini", "flash", 0.30, 2.50, quality=88),
    ModelSpec("openrouter", "qwen", 0.12, 0.39, quality=79, supports_tools=False),
]


def test_keys_are_random_and_hash_stable():
    a, b = generate_key(), generate_key()
    assert a != b and a.startswith("tmt_")
    assert hash_key(a) == hash_key(a) and len(hash_key(a)) == 64


def test_parse_chaos_variants():
    assert parse_chaos(None) == set()
    assert parse_chaos("fail-provider=groq") == {"groq"}
    assert parse_chaos("fail-provider=Groq,gemini") == {"groq", "gemini"}
    assert parse_chaos("fail-provider=groq; fail-provider=gemini") == {"groq", "gemini"}
    assert parse_chaos("something-else=1") == set()


def test_chain_one_model_per_provider_cheapest():
    chain = build_chain("auto", "cheapest", MODELS)
    assert [m.id for m in chain] == ["groq/small", "openrouter/qwen", "gemini/flash"]


def test_chain_quality_policy():
    chain = build_chain("auto", "quality", MODELS)
    assert [m.provider for m in chain] == ["gemini", "groq", "openrouter"]
    assert chain[1].upstream == "big"


def test_chain_pins_known_model_then_policy():
    chain = build_chain("groq/big", "cheapest", MODELS)
    assert [m.id for m in chain] == ["groq/big", "openrouter/qwen", "gemini/flash"]
    # bare upstream name also pins when unique
    assert build_chain("flash", "cheapest", MODELS)[0].id == "gemini/flash"


def test_chain_filters_models_without_tools():
    chain = build_chain("auto", "cheapest", MODELS, needs_tools=True)
    assert "openrouter" not in {m.provider for m in chain}


def test_settings_trim_pasted_whitespace_and_quotes(monkeypatch):
    from tomato.config import Settings

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_value\n")
    monkeypatch.setenv("ADMIN_TOKEN", '  "admin-secret"  ')
    monkeypatch.setenv("MOCK_PROVIDERS", " mock-x , mock-y \n")
    s = Settings()
    assert s.groq_api_key == "gsk_test_value"
    assert s.admin_token == "admin-secret"
    assert s.mock_providers == ["mock-x", "mock-y"]
