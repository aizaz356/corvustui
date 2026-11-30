from __future__ import annotations

import pytest
from pydantic import ValidationError

from corvustui.config import (
    Config,
    MemoryCfg,
    SafetyCfg,
    find_config,
    home_dir,
    load_config,
    load_yaml_dir,
    save_config,
)
from corvustui.errors import ConfigError


def test_defaults_include_all_provider_families():
    cfg = Config()
    assert {
        "ollama", "vllm", "openai", "groq", "anthropic", "gemini", "openrouter",
    } <= set(cfg.providers)
    assert cfg.default_provider == "ollama"
    assert cfg.providers["ollama"].kind == "ollama"


def test_openrouter_preset():
    cfg = Config(providers={"openrouter": {}})
    provider = cfg.providers["openrouter"]
    assert provider.kind == "openai_compat"
    assert provider.base_url == "https://openrouter.ai/api/v1"
    assert provider.api_key_env == "OPENROUTER_API_KEY"
    assert provider.default_model == "openai/gpt-4o-mini"
    assert provider.extra["headers"]["X-Title"] == "CorvusTUI"


def test_search_defaults_to_auto(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    cfg = Config()
    assert cfg.search.backend == "auto"
    assert cfg.search.effective_backend() == "duckduckgo"
    assert cfg.search.describe() == "duckduckgo"


def test_search_auto_prefers_tavily_with_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    cfg = Config()
    assert cfg.search.effective_backend() == "tavily"
    assert cfg.search.describe() == "tavily"


def test_search_explicit_backend_and_validation():
    cfg = Config(search={"backend": "tavily", "max_results": 8})
    assert cfg.search.effective_backend() == "tavily"
    assert cfg.search.max_results == 8
    with pytest.raises(ValidationError):
        Config(search={"backend": "altavista"})


def test_preset_merge_keeps_base_url_and_overrides_model():
    cfg = Config(providers={"ollama": {"default_model": "mistral:7b"}})
    provider = cfg.providers["ollama"]
    assert provider.default_model == "mistral:7b"
    assert provider.base_url == "http://localhost:11434"
    assert provider.kind == "ollama"


def test_unknown_provider_entry_gets_defaults():
    cfg = Config(providers={"local": {"default_model": "m", "base_url": "http://localhost:1234/v1"}})
    assert cfg.providers["local"].kind == "openai_compat"


def test_invalid_default_provider_falls_back_to_first_enabled():
    cfg = Config(
        default_provider="missing",
        providers={
            "off": {"default_model": "a", "enabled": False},
            "on": {"default_model": "b"},
        },
    )
    assert cfg.default_provider == "on"
    assert cfg.enabled_providers() == ["on"]


def test_no_enabled_providers_is_rejected():
    with pytest.raises(ValidationError):
        Config(providers={"off": {"default_model": "a", "enabled": False}})


def test_env_expansion_and_api_key(monkeypatch):
    monkeypatch.setenv("MY_BASE", "http://example.test/v1")
    monkeypatch.setenv("MY_KEY", "secret-value")
    cfg = Config(providers={"x": {
        "default_model": "m",
        "base_url": "${MY_BASE}",
        "api_key_env": "MY_KEY",
    }})
    provider = cfg.providers["x"]
    assert provider.base_url == "http://example.test/v1"
    assert provider.api_key == "secret-value"


def test_provider_cfg_accepts_model_shorthand():
    cfg = Config(providers={"openai": "gpt-4o-mini"})
    assert cfg.providers["openai"].default_model == "gpt-4o-mini"
    assert cfg.providers["openai"].api_key_env == "OPENAI_API_KEY"


def test_load_config_roundtrip(tmp_path):
    cfg = Config(providers={"openai": {"default_model": "gpt-4o"}})
    path = save_config(cfg, tmp_path / "nested" / "config.yaml")
    assert path.is_file()
    loaded = load_config(path)
    assert loaded.providers["openai"].default_model == "gpt-4o"
    assert loaded.default_provider == "openai"


def test_load_missing_explicit_path_raises(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_load_invalid_yaml_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("providers: [", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_find_config_prefers_explicit(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text("default_provider: ollama\n", encoding="utf-8")
    assert find_config(path) == path.resolve()


def test_home_dir_honours_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CORVUS_HOME", str(tmp_path / "custom-home"))
    assert home_dir() == (tmp_path / "custom-home").resolve()


def test_load_yaml_dir_finds_packaged_personas_and_skills():
    personas = load_yaml_dir("personas")
    skills = load_yaml_dir("skills")
    assert "default" in personas and "coder" in personas
    assert "code_review" in skills
    assert "system" in personas["default"]
    assert "instructions" in skills["code_review"]


def test_yaml_dir_user_override_wins(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "personas").mkdir(parents=True)
    (home / "personas" / "default.yaml").write_text(
        "name: default\nsystem: custom prompt\n", encoding="utf-8"
    )
    monkeypatch.setenv("CORVUS_HOME", str(home))
    assert load_yaml_dir("personas")["default"]["system"] == "custom prompt"


def test_config_accessors():
    cfg = Config(agent={"max_iterations": 4, "context_budget_tokens": 2048},
                 memory=MemoryCfg(enabled=True, auto_store=True),
                 safety=SafetyCfg(mode="audit"))
    assert cfg.max_iterations == 4
    assert cfg.context_budget_tokens == 2048
    assert cfg.auto_memory is True
    assert cfg.provider("ollama").kind == "ollama"
    with pytest.raises(ConfigError):
        cfg.provider("does-not-exist")
