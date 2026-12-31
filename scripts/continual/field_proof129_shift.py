"""Resample existing hand challenges at the Ready feedback clock."""
from pathlib import Path
import sys

from . import isolation119_scenes as varied, isolation119_window as striped
from .field_proof129_wait import sim, physics, source, study, ROOT


class View(sim.Rolling):
    def __init__(self, streams, initial, j, scene, family):
        self.queue = sim.pairing.DeskQueue()
        self.side, self.arm = streams
        first = sim.images.cam.geometry(initial[0])
        hand = family.Presentation(first, j, scene)
        exposure = varied.Lighting if family is varied else striped.Shade
        for stream in streams:
            stream.next -= .4
            stream.full = exposure(stream.full, stream.cfg, hand, first)
        self.start = sim.ORIGIN
        self.blade = self.reference(list(self.side.read_until(self.start, initial, 0.))[-4:])


def setup(name, i, j, scene):
    p = source.play.practice.prepare("mjpg-same", i)[0][j]
    world = physics.Field(p)
    family = {"varied": varied, "striped": striped}[name]
    camera = (varied.Offer if family is varied else striped.Window)(j, 0, scene)
    view = View(camera.pair._streams, world.start, j, scene, family)
    return p, world, view


def dependencies():
    return (Path(__file__), Path(varied.__file__), Path(striped.__file__), ROOT/"TRANSFER.md")


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions")
    for name in sys.argv[1:]:
        study(name, varied.SCENES, setup=lambda *args: setup(name, *args), extra=dependencies())
