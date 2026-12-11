"""The engine's set_shift on both Forge Neo calling conventions, without Forge: a newer Forge Neo's
set_shift(shift, width, height), whose return value goes in the infotext as Shift / Hires Shift, and an older one's
call by keyword, whose return value it ignores. Ideogram sets the shift from the picture's size and leaves use_shift
off (no Shift slider), so it returns None and the infotext has no Shift on either, as before."""

import importlib
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forge_ideogram.native import schedule  # noqa: E402

ENGINE = "forge_ideogram.native.engine"


def module(name, **attributes):
    result = types.ModuleType(name)
    for key, value in attributes.items():
        setattr(result, key, value)
    return result


class NewBase:
    """A newer Forge Neo's ForgeDiffusionEngine: set_shift(shift, width, height) returns the shift applied."""

    def set_shift(self, shift, width, height):
        raise AssertionError("Ideogram sets its shift itself")


class Predictor:
    def set_parameters(self, shift):
        self.shift = shift


@pytest.fixture
def engine(monkeypatch):
    """An Ideogram engine (4, or 4.6 with references), imported against stand-ins for the Forge modules it reads."""
    comfy = module("backend.text_processing._comfy", INF=float("inf"), SDClipModel=object, SDTokenizer=object)
    emphasis = module("backend.text_processing.emphasis")
    latent = module("huggingface_guess.latent", Flux2=object)
    model_list = module("huggingface_guess.model_list", BASE=object, ModelType=types.SimpleNamespace(FLOW="FLOW"))
    stubs = {
        "backend": module("backend", memory_management=module("backend.memory_management")),
        "backend.args": module("backend.args", dynamic_args=types.SimpleNamespace()),
        "backend.diffusion_engine": module("backend.diffusion_engine"),
        "backend.diffusion_engine.base": module("backend.diffusion_engine.base", ForgeDiffusionEngine=NewBase,
                                                ForgeObjects=object),
        "backend.misc": module("backend.misc"),
        "backend.misc.image_resize": module("backend.misc.image_resize", resize_reference=None),
        "backend.patcher": module("backend.patcher"),
        "backend.patcher.clip": module("backend.patcher.clip", CLIP=object),
        "backend.patcher.unet": module("backend.patcher.unet", UnetPatcher=object),
        "backend.patcher.vae": module("backend.patcher.vae", VAE=object),
        "backend.text_processing": module("backend.text_processing", emphasis=emphasis, _comfy=comfy),
        "backend.text_processing.emphasis": emphasis,
        "backend.text_processing._comfy": comfy,
        "huggingface_guess": module("huggingface_guess", latent=latent, model_list=model_list),
        "huggingface_guess.latent": latent,
        "huggingface_guess.model_list": model_list,
    }
    stubs["backend.memory_management"] = stubs["backend"].memory_management
    for name, stub in stubs.items():
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.setattr(schedule, "_size", list(schedule._size))  # set_size changes it: the other tests get it back
    for name in (ENGINE, "forge_ideogram.native.model", "forge_ideogram.native.text_engine"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    engine_module = importlib.import_module(ENGINE)
    # Ideogram 4's unconditional model: none loaded here
    monkeypatch.setattr(engine_module.guidance, "extra_patchers", lambda: [])

    def make(references):
        result = engine_module.IdeogramEngine.__new__(engine_module.IdeogramEngine)
        result.use_shift = False  # as ForgeDiffusionEngine.__init__ leaves it
        result.ideogram_references = references
        unet = types.SimpleNamespace(model=types.SimpleNamespace(predictor=Predictor()),
                                     extra_model_patchers_during_sampling=[])
        result.forge_objects = types.SimpleNamespace(unet=unet)
        return result

    yield make
    for name in (ENGINE, "forge_ideogram.native.model", "forge_ideogram.native.text_engine"):
        sys.modules.pop(name, None)


def shift_of(references, width, height):
    _, _, mu, _, alpha, *_ = schedule.IDEOGRAM46 if references else schedule.DEFAULT
    return schedule.shift_of(width, height, mu, alpha)


@pytest.mark.parametrize("references", [False, True])
def test_positional_size_sets_the_shift_and_returns_none(engine, references):
    model = engine(references)
    # a newer Forge Neo's convention: no Shift in the infotext, as before
    assert model.set_shift(3.0, 1344, 768) is None
    assert model.forge_objects.unet.model.predictor.shift == pytest.approx(shift_of(references, 1344, 768))
    assert schedule._size == [1344, 768]


@pytest.mark.parametrize("references", [False, True])
def test_keyword_size_as_processing_calls_it(engine, references):
    model = engine(references)
    # both Forge Neos' processing.py call it by keyword; the slider's value plays no part
    assert model.set_shift(shift=9.0, width=1024, height=1024) is None
    assert model.forge_objects.unet.model.predictor.shift == pytest.approx(shift_of(references, 1024, 1024))
    assert schedule._size == [1024, 1024]


def test_ideogram4_is_2_at_1024(engine):
    model = engine(False)
    model.set_shift(3.0)  # without the size, as an older caller may: 1024 x 1024
    assert model.forge_objects.unet.model.predictor.shift == pytest.approx(2.0)


def test_returns_the_shift_applied_with_use_shift(engine):
    # Forge's contract, should the engine ever show a Shift: the value it sampled with
    model = engine(True)
    model.use_shift = True
    assert model.set_shift(3.0, 1344, 768) == pytest.approx(shift_of(True, 1344, 768))
    assert model.set_shift(shift=3.0, width=2048, height=2048) == model.forge_objects.unet.model.predictor.shift
