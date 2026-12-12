"""Evaluator-only SO-101 transfer conditions. Never pass a profile to the player."""

from types import MappingProxyType

from .tt1060_bounce_world import BounceWorld, Physics


# All assignments are fixed across the matched releases. Neither the release
# distribution nor the robot's initial configuration depends on this table.
PROFILES = MappingProxyType({
    'native': Physics(),
    'loaded': Physics(mass=1.18, drag=.86, paddle_mass=1.40,
                      stiffness=.74, damping=1.64, friction=1.32,
                      armature=1.24, gain=.74, strength=.82, delay_steps=4),
    'light': Physics(mass=.90, drag=1.27, gravity=.83, paddle_mass=.82,
                     stiffness=1.18, damping=.92, friction=.76,
                     armature=.84, gain=1.12, strength=.97, delay_steps=2),
    'worn': Physics(mass=.95, drag=1.19, paddle_mass=1.15,
                    stiffness=.81, damping=2.12, friction=.58,
                    armature=1.12, gain=.68, strength=.76, delay_steps=8),
    'stiff': Physics(mass=1.25, drag=.93, gravity=1.19, paddle_mass=1.31,
                     stiffness=1.38, damping=1.52, friction=1.44,
                     armature=.90, gain=1.07, strength=.91, delay_steps=6),
})
SCREEN = ('native', 'loaded', 'light')
CONFIRM = ('worn', 'stiff')
COMPARISONS = ('native', *CONFIRM)
SCREEN_SEEDS = tuple(range(1075000000, 1075000024))
CONFIRM_SEEDS = tuple(range(1075900000, 1075900048))


def make_world(profile='native', **kwargs):
    """Return an unmodified TT1060 public interface for the requested condition."""
    if profile not in PROFILES:
        raise ValueError(f'Unknown physics profile {profile!r}')
    if 'physics' in kwargs:
        raise ValueError('Select a named physics profile')
    if profile == 'native':
        return BounceWorld(**kwargs)
    return BounceWorld(physics=PROFILES[profile], **kwargs)
