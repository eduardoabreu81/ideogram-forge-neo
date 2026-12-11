# Ideogram for Forge Neo
# An "ideogram" UI preset, added at runtime, in whichever preset system the installed Forge Neo has:
#   - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
#     with register_arch from on_ui_settings, since Forge clears them before every UI build. The preset then shows in
#     the Presets Editor, where the user can change it (user.json keeps the changes);
#   - before it: PresetArch gains a member and the preset's options are registered through Forge Neo's own
#     presets.register, so they behave like every other preset's.
# Its defaults are Ideogram 4's V4_DEFAULT_20 in both; Ideogram 4.6's own settings are switched to by sampling.py.

from enum import Enum

from modules_forge import presets

from . import schedule

PRESET = "ideogram"
NAME = "Ideogram"  # the preset's name in the registry: the UI Preset dropdown shows it
SAMPLER = "Euler"


def _add_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]
    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_, member._value_ = name, value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)
    type.__setattr__(enum_cls, name, member)  # EnumType.__setattr__ refuses new members
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(presets, "register_arch")


def preset() -> dict:
    """The preset for register_arch: Ideogram 4's defaults in txt2img, Hires. fix and img2img (sampling.py compares the
    page against them); a size of 0 keeps the one on screen, as in Forge's own presets."""
    _, label, _, _, _, steps, cfg = schedule.DEFAULT
    first = {"sampler": SAMPLER, "scheduler": label, "step": steps, "cfg": cfg, "width": 0, "height": 0,
             "batch_size": 1}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": steps, "cfg": cfg,
             "width": 0, "height": 0}
    return {"name": NAME, "arch": PRESET, "t2i": first, "hr": hires, "i2i": dict(first)}


def _register_arch() -> None:
    try:
        if PRESET not in presets.PresetArch.choices():  # already there: Forge's own, or registered this UI build
            presets.register_arch(PRESET, preset())
    except Exception as e:  # noqa: BLE001 - the model still works: Euler, Ideogram 4 Default, 20 steps, CFG 7 by hand
        print(f"[Ideogram] could not add the {NAME} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register the preset at every UI build. scripts/ideogram.py calls this on every load of
    the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    arch = _add_member(presets.PresetArch, PRESET)
    _, label, _, _, _, steps, cfg = schedule.DEFAULT
    presets.SAMPLERS[arch] = SAMPLER
    presets.SCHEDULERS[arch] = label
    presets.STEPS[arch] = steps
    presets.CFG[arch] = cfg

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if (key.startswith(f"{PRESET}_") or key.endswith(f"_{PRESET}")) and key not in shared.opts.data_labels:
            shared.opts.add_option(key, info)
