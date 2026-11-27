from __future__ import annotations

import pytest

from corvustui.personas import PersonaEngine


def test_load_packaged_personas_and_skills():
    engine = PersonaEngine.load()
    assert "default" in engine.persona_names
    assert "coder" in engine.persona_names
    assert "code_review" in engine.skill_names
    assert engine.get_persona("default").system
    assert engine.get_skill("code_review").instructions


def test_dict_views():
    engine = PersonaEngine.load()
    personas = engine.persona_dict()
    skills = engine.skill_dict()
    assert personas["coder"]["system"]
    assert skills["research"]["instructions"]


def test_unknown_names_raise():
    engine = PersonaEngine.load()
    with pytest.raises(KeyError):
        engine.get_persona("nope")
    with pytest.raises(KeyError):
        engine.get_skill("nope")


def test_custom_engine():
    from corvustui.personas import Persona, Skill

    engine = PersonaEngine(
        {"x": Persona("x", "prompt")},
        {"y": Skill("y", "desc", "do it")},
    )
    assert engine.persona_names == ["x"]
    assert engine.skill_names == ["y"]
