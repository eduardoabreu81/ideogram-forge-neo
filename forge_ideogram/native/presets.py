# Ideogram for Forge Neo
# An "ideogram" UI preset, added at runtime: PresetArch gains a member and the preset's options are registered through
# Forge Neo's own presets.register, so they behave like every other preset's. Its defaults are Ideogram 4's
# V4_DEFAULT_20; Ideogram 4.6's own settings are switched to by sampling.py.

from enum import Enum

from modules_forge import presets

from . import schedule

PRESET = "ideogram"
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


def register() -> None:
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
