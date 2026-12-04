import pytest

from rag.config import DEFAULT_EMBED_MODEL, DEFAULT_LLM_MODEL, ConfigError, Settings

ENV_VARS = (
    "NVIDIA_API_KEY", "NVIDIA_BASE_URL", "EMBED_MODEL", "LLM_MODEL", "RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP",
    "RAG_TOP_K", "LLM_EXPANSION_REASONING", "LLM_ANSWER_REASONING", "NVIDIA_TIMEOUT", "NVIDIA_MAX_RETRIES",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_missing_key_is_a_clear_error():
    with pytest.raises(ConfigError, match="NVIDIA_API_KEY is not set"):
        Settings.from_env(load_env_file=False)


def test_defaults(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "  abc  ")
    settings = Settings.from_env(load_env_file=False)
    assert settings.api_key == "abc"
    assert settings.embed_model == DEFAULT_EMBED_MODEL
    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.expansion_reasoning == "none"
    assert settings.answer_reasoning == "low"


def test_overrides(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "abc")
    monkeypatch.setenv("LLM_MODEL", "some/model")
    monkeypatch.setenv("RAG_TOP_K", "8")
    monkeypatch.setenv("LLM_ANSWER_REASONING", "")
    monkeypatch.setenv("NVIDIA_BASE_URL", "https://example.test/v1/")
    settings = Settings.from_env(load_env_file=False)
    assert settings.llm_model == "some/model"
    assert settings.top_k == 8
    assert settings.answer_reasoning == ""
    assert settings.base_url == "https://example.test/v1"


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("RAG_TOP_K", "zero", "whole number"),
        ("RAG_TOP_K", "0", "at least 1"),
        ("RAG_CHUNK_OVERLAP", "5000", "smaller than RAG_CHUNK_SIZE"),
        ("LLM_ANSWER_REASONING", "max", "none, low, high"),
        ("NVIDIA_TIMEOUT", "-1", "greater than 0"),
    ],
)
def test_invalid_values(monkeypatch, name, value, message):
    monkeypatch.setenv("NVIDIA_API_KEY", "abc")
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(load_env_file=False)
