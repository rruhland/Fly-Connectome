"""CL1901. Re-render development releases with reaction of the flexible blade."""
from pathlib import Path
from unittest.mock import patch

from . import blade_reaction as study


def condition(panel):
    from . import depth_rescue, short_flight
    return {"short": short_flight, "lively": depth_rescue}[panel]


def generate():
    from . import sliding_drop, flexible_desk, blade_sessions
    ball = sliding_drop.Ball
    old = ball.move

    def move(self, dt, gravity, previous, current, t):
        n = len(self.hits)
        before = self.velocity.copy()
        old(self, dt, gravity, previous, current, t)
        if len(self.hits) == n:
            return
        if gravity:
            before[2] -= 9.81/600
        normal = (self.velocity-before) @ current.rotation[:, 2]
        assert self.rig.blade_gain == .65
        self.hits[-1]["reaction"] = study.react(self.flex.modes, normal, self.elasticity)

    files = [Path(m.__file__) for m in (study, sliding_drop, flexible_desk, blade_sessions)]
    files.extend([Path(__file__), study.PLAN])
    for panel, i in study.roster():
        src = condition(panel)
        pins = src.films.src.pins(files+src.inputs())
        with patch.object(src, "ROOT", study.ROOT/panel), patch.object(ball, "move", move):
            for k in study.ROLES:
                mode = src.fresh.mode(i)
                dest = src.ROOT/k
                dest.mkdir(exist_ok=True, parents=True)
                if not (dest/f"cost-{mode}-{i}.json").exists():
                    with src.config(i, k):
                        src.trial.generate(i, mode, pins)
                record, = src.pair.read(src.path(i, k))
                assert all("reaction" in h for h in record["contacts"])


if __name__ == "__main__":
    generate()
