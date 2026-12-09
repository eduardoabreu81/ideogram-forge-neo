# Ideogram for Forge Neo
# Ideogram's noise schedules (scheduler.py and sampler_configs.py of Ideogram 4 and 4.6, Apache-2.0) as entries of
# Forge's Schedule type list.
#
# The steps are evenly spaced quantiles of a logit-normal distribution whose mean grows with the picture's size:
#   t(u) = 1 - expit(mean + std * probit(u)),   mean = mu + alpha * ln(pixels / 512^2)
# clamped by log-SNR at both ends; Forge's sigma is the model's 1 - t. The presets differ in mu, std and alpha (their
# step counts and guidance are Forge's own controls, and guidance.py adds the polish steps):
#   Ideogram 4   V4_DEFAULT_20 (0, 1.75), V4_TURBO_12 (0.5, 1.75), V4_QUALITY_48 (0, 1.5), alpha 0.5
#   Ideogram 4.6 V4_6_TURBO_12 (1.25, 2.25), alpha 0.25
#
# Any other Schedule type runs on Forge's flow predictor, whose time shift the engine sets from the same mean
# (shift_of): the logistic curve of a shift is close to the logit-normal at std 1.75, so Simple or Beta stay near the
# reference at every size.

import math

import torch

LOGSNR_MIN, LOGSNR_MAX = -15.0, 18.0
KNOWN_PIXELS = 512 * 512

# name, label, mu, std, alpha, steps, CFG
PRESETS = (
    ("ideogram4_default", "Ideogram 4 Default", 0.0, 1.75, 0.5, 20, 7.0),
    ("ideogram4_turbo", "Ideogram 4 Turbo", 0.5, 1.75, 0.5, 12, 7.0),
    ("ideogram4_quality", "Ideogram 4 Quality", 0.0, 1.5, 0.5, 48, 7.0),
    ("ideogram46", "Ideogram 4.6", 1.25, 2.25, 0.25, 12, 1.0),
)
DEFAULT, IDEOGRAM46 = PRESETS[0], PRESETS[3]
# labels another Ideogram extension gave the same schedules: an infotext or saved preset with one still finds them
ALIASES = {"ideogram46": ("Ideogram 4 Edit", "ideogram4_edit")}

# the size of the sampling pass about to run: Forge calls the engine's set_shift with it before every pass (Hires fix
# too), and a Schedule type function is not told the size
_size = [1024, 1024]


def set_size(width: int, height: int) -> None:
    _size[:] = int(width), int(height)


def mean_of(width: int, height: int, mu: float, alpha: float) -> float:
    return mu + alpha * math.log((width * height) / KNOWN_PIXELS)


def shift_of(width: int, height: int, mu: float = 0.0, alpha: float = 0.5) -> float:
    """The time shift whose curve follows the schedule's mean at this size (2 at 1024 x 1024 for Ideogram 4)."""
    return math.exp(mean_of(width, height, mu, alpha))


def sigmas(steps: int, width: int, height: int, mu: float, std: float, alpha: float) -> torch.Tensor:
    """steps + 1 descending sigmas, the last 0 (the clamp leaves 6e-4: the last step finishes the picture)."""
    mean = mean_of(width, height, mu, alpha)
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t = t.clamp(1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX)), 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN)))
    out = (1.0 - t).flip(0)
    out[-1] = 0.0
    return out.to(torch.float32)


def preset(name_or_label: str):
    for entry in PRESETS:
        if name_or_label in (entry[0], entry[1], *ALIASES.get(entry[0], ())):
            return entry
    return None


def _function(mu, std, alpha):
    def scheduler(n, sigma_min=None, sigma_max=None, device="cpu", **kwargs):
        return sigmas(n, _size[0], _size[1], mu, std, alpha).to(device)

    return scheduler


def register() -> None:
    """Add the schedules to Forge's Schedule type list (all, visible, and the lookup maps with the aliases)."""
    from modules import sd_samplers_kdiffusion, sd_schedulers
    from modules.shared import opts

    known = {s.name for s in sd_schedulers.all_schedulers}
    hidden = set(getattr(opts, "hide_schedulers", None) or [])
    for name, label, mu, std, alpha, *_ in PRESETS:
        if name in known:
            continue
        scheduler = sd_schedulers.Scheduler(name, label, _function(mu, std, alpha))
        if name in ALIASES:
            scheduler.aliases = list(ALIASES[name])
        sd_schedulers.all_schedulers.append(scheduler)
        if label not in hidden:
            sd_schedulers.schedulers.append(scheduler)
    for scheduler in sd_schedulers.schedulers:
        sd_schedulers.schedulers_map.setdefault(scheduler.name, scheduler)
        sd_schedulers.schedulers_map.setdefault(scheduler.label, scheduler)
        for alias in getattr(scheduler, "aliases", None) or ():
            sd_schedulers.schedulers_map.setdefault(alias, scheduler)
    if hasattr(sd_samplers_kdiffusion, "k_diffusion_scheduler"):
        sd_samplers_kdiffusion.k_diffusion_scheduler = {x.name: x.function for x in sd_schedulers.schedulers}
