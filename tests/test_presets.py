"""The ideogram UI preset in both preset systems of Forge Neo, without Forge: the registry (register_arch, from
on_ui_settings) and the older per-architecture tables (PresetArch member + presets.register)."""

import enum
import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_ideogram.native import detect, sampling, schedule  # noqa: E402

PRESETS = "forge_ideogram.native.presets"
SAMPLING = {"sampler", "scheduler", "step", "cfg", "width", "height", "batch_size", "dcfg", "shift"}


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


def registry(builtin=("sd", "klein")):
    registered = {}

    class PresetArch:
        @staticmethod
        def choices():
            return list(builtin) + list(registered)

    def register_arch(arch, preset):
        assert arch not in PresetArch.choices()
        registered[arch] = preset

    return module("modules_forge.presets", PresetArch=PresetArch, register_arch=register_arch), registered


def callbacks():
    added = []
    return module("modules.script_callbacks", on_ui_settings=added.append), added


@pytest.fixture
def load(monkeypatch):
    """presets.py imported against stand-ins for modules_forge.presets and the modules it reads."""

    def load(presets_module, **others):
        stubs = {"modules": module("modules"), "modules_forge": module("modules_forge"),
                 "modules_forge.presets": presets_module, **others}
        for name, stub in stubs.items():
            monkeypatch.setitem(sys.modules, name, stub)
        monkeypatch.delitem(sys.modules, PRESETS, raising=False)
        return importlib.import_module(PRESETS)

    yield load
    sys.modules.pop(PRESETS, None)


def test_registers_at_ui_settings(load):
    presets_module, registered = registry()
    script_callbacks, added = callbacks()
    presets = load(presets_module, **{"modules.script_callbacks": script_callbacks})
    assert presets.uses_registry()
    presets.register()  # the tables' path does nothing here
    assert registered == {}
    presets.hook()
    assert len(added) == 1
    added[0]()
    added[0]()  # a second UI build in the same run: already there, no error
    preset = registered["ideogram"]
    assert (preset["name"], preset["arch"]) == ("Ideogram", "ideogram")
    t2i = preset["t2i"]
    assert (t2i["sampler"], t2i["scheduler"], t2i["step"], t2i["cfg"]) == ("Euler", "Ideogram 4 Default", 20, 7.0)
    assert preset["hr"]["sampler"] == "Use same sampler"
    assert "shift" not in preset  # no Shift slider: the engine sets the shift from the size
    for part in ("t2i", "hr", "i2i"):
        assert set(preset[part]) <= SAMPLING
        assert (preset[part]["width"], preset[part]["height"]) == (0, 0)


def test_carries_the_defaults_the_page_switch_knows(load):
    # sampling.py moves the page to Ideogram 4.6's values only while it still shows Ideogram 4's
    presets = load(registry()[0])
    for part in ("t2i", "i2i"):
        values = presets.preset()[part]
        assert sampling.matches(sampling.FOUR, values["step"], values["cfg"], values["scheduler"])
        # an Ideogram 4.6 checkpoint chosen on the preset's values gets 12 steps, CFG 1, Ideogram 4.6
        chosen = sampling.page_values(detect.IDEOGRAM_46, values["step"], values["cfg"], values["scheduler"])
        assert chosen == (schedule.IDEOGRAM46[5], schedule.IDEOGRAM46[6], schedule.IDEOGRAM46[1])


def test_leaves_a_built_in_ideogram_alone(load):
    presets_module, registered = registry(builtin=("sd", "ideogram"))
    script_callbacks, added = callbacks()
    presets = load(presets_module, **{"modules.script_callbacks": script_callbacks})
    presets.hook()
    added[0]()
    assert registered == {}


def test_tables_add_member_and_options(load):
    PresetArch = enum.Enum("PresetArch", {"sd": 1, "klein": 2})
    tables = {name: {} for name in ("SAMPLERS", "SCHEDULERS", "STEPS", "CFG")}

    def register(templates):
        for arch in PresetArch:
            templates[f"{arch.name}_t2i_step"] = types.SimpleNamespace(default=tables["STEPS"].get(arch, 20))
            templates[f"forge_checkpoint_{arch.name}"] = types.SimpleNamespace(default=None)

    added = {}
    opts = types.SimpleNamespace(data_labels={}, add_option=added.__setitem__)
    presets = load(module("modules_forge.presets", PresetArch=PresetArch, register=register, **tables),
                   **{"modules.shared": module("modules.shared", opts=opts)})
    assert not presets.uses_registry()
    presets.hook()  # nothing to hook without the registry
    presets.register()
    assert "ideogram" in PresetArch.__members__
    arch = PresetArch["ideogram"]
    assert (tables["SCHEDULERS"][arch], tables["STEPS"][arch], tables["CFG"][arch]) == ("Ideogram 4 Default", 20, 7.0)
    assert sorted(added) == ["forge_checkpoint_ideogram", "ideogram_t2i_step"]
    assert added["ideogram_t2i_step"].default == 20
