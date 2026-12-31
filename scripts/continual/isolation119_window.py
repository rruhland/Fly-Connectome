"""Changed lighting, presentation and delay. Entirely simulated."""
from dataclasses import asdict, replace
from time import process_time

import numpy as np

from . import isolation119_contrast as contrast, isolation119_play as active
from . import isolation119_scenes as scenes, desk_stress49_reissue as verify
from .isolation119_trials import ROOT, Views, app, trial, source, wait, write, delivery

DELAY = .009602
HEIGHTS = (0, 160)
NEGATIVE = ("pinch", "glove", "stem")


class Presentation(scenes.Presentation):
    def __init__(self, initial, j, scene):
        super().__init__(initial, j, scene)
        self.axis, self.tangent = self.tangent, -self.axis
        self.tilt *= -1
        self.opening *= .78
        self.stem *= 1.15
        self.diagonal = np.array([.009*(-1)**j, 0., 0.])

    def position(self, t):
        p = super().position(t)
        return p+self.diagonal*((self.center[2]-p[2])/self.depth)


class Shade(scenes.Lighting):
    def __init__(self, stream, cfg, hand, first):
        import cv2
        import math
        # Apply a camera-dependent white balance and directional shading
        # to all surfaces, including fingers and the ball, before JPEG.
        gains = (.91, .99, 1.03) if stream.wrist else (1.04, 1., .97)
        self.lut = np.clip(np.arange(256)[:, None, None]*gains, 0, 255).astype(np.uint8)
        h, w = stream.background.shape[:2]
        y, x = np.ogrid[:h, :w]
        band = 1.+np.tanh((x-.35*w-.31*y)/33.)
        self.shade = np.repeat(np.uint8(8.*band)[:, :, None], 3, axis=2)
        for row in range(18, int(h*.65), 23):
            left = int(w*(.40+.08*math.cos(.03*row)))
            cv2.rectangle(stream.background, (left, row), (int(.78*w), row+4), (139, 137, 122), -1)
        super().__init__(stream, cfg, hand, first)

    def _expose(self, stamp, sample, empty):
        import cv2
        hand = self.hand
        class Cast:
            def paint(_, image, *args):
                hand.paint(image, *args)
                cv2.LUT(image, self.lut, dst=image)
                cv2.subtract(image, self.shade, dst=image)
        self.hand = Cast()
        try:
            return super()._expose(stamp, sample, empty)
        finally:
            self.hand = hand


class Window:
    def __init__(self, j, h, scene):
        self.j, self.scene = j, scene
        camera = scenes.cam
        rig = scenes.dc.Rig(table_at=(.472, -.060, .147), table_f=542.,
                            wrist_aim=(-.048, 1., .51), wrist_f=253.)
        side = replace(camera.SIDE, gain=.97, age_s=.041, process_s=.00481,
                       jitter_s=.0006, shutter_s=.030, quality=83)
        wrist = replace(camera.WRIST, period_s=.0333, gain=.93, age_s=.036,
                        jitter_s=.0004, shutter_s=.022, quality=81)
        self.pair = camera.Cameras(2119600+h+j, mode="mjpg", rig=rig, side=side, wrist=wrist)
        self.hand = None

    def step(self, samples):
        if self.hand is None:
            first = scenes.cam.geometry(samples[0])
            self.hand = Presentation(first, self.j, self.scene)
            for s in self.pair._streams:
                s.full = Shade(s.full, s.cfg, self.hand, first)
        frames = self.pair.step(samples)
        self.blade = self.pair.blade
        return frames


def setup(h):
    p, k, _, cfg = source.source(4, h)
    return p, k, dict(cfg, delay=DELAY)


def holds():
    for h in HEIGHTS:
        p, k, cfg = setup(h)
        for scene in NEGATIVE:
            for j, x in enumerate(p):
                row = wait(x, k, Window(j, h, scene), cfg, False, contrast.Observer)
                yield dict(row, height=h, scene=scene, j=j)


class Original(app.Vision):
    def __init__(self):
        super().__init__(True)

    def observe(self, obs):
        self.images = None
        return super().observe(obs)


def released(h, w, params):
    start = process_time()
    dst = ROOT/f"window-{h}.json.gz"
    if dst.exists():
        raise FileExistsError(dst)
    p, k, cfg = setup(h)
    groups = {name: {key: [] for key in active.ROLES} for name in ("impulse", "contrast")}
    with trial.exchange(cfg["delay"]):
        for key in active.ROLES:
            agent = app.Skill(w, key)
            old = app.Skill(w, key)
            shared = True
            for j, x in enumerate(p):
                view = Window(j, h, "open")
                def run(a, observer):
                    before, trace = a.save()
                    actor = a.session(params)
                    actor.vision = observer()
                    r, reading = trial.play_one(x, k, Views(view), np.zeros(3), cfg, actor)
                    final = active.earlier.finish(key, a, actor, reading)
                    r.update(i=h, j=j, before=before, trace=trace, **final)
                    if key == "fixed":
                        assert (before, trace) == a.save()
                    return r, getattr(actor.vision, "evidence", None)
                row, e = run(agent, contrast.Observer)
                row["evidence"] = asdict(e) if e else None
                shared = shared and (e is None or e.isolated)
                if shared:
                    # The prior actor gets identical receipts so long as
                    # every decision still matches. Reissue every read.
                    check = old.session(params)
                    check.vision = Original()
                    seen, commands = verify.reissue(row["log"], check)
                    assert commands == row["command"]
                    active.earlier.finish(key, old, check, seen)
                    assert old.save() == agent.save()
                    original = row
                else:
                    view = Window(j, h, "open")
                    original, _ = run(old, Original)
                assert original["turn"] == (list(e.turn) if e else None)
                groups["impulse"][key].append(None if shared else original)
                groups["contrast"][key].append(row)
                print(h, key, j, row["start"], original["start"], row["combined"],
                      original["combined"], round(process_time()-start, 1), flush=True)
    delivery.store(dst, dict(groups=groups, height=h, cpu=process_time()-start))


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(1)
    import sys
    if sys.argv[1:] == ["holds"]:
        write("window-held", holds())
    elif sys.argv[1:] == ["play"]:
        _, weights, _, parameters = active.earlier.materials()
        for height in HEIGHTS:
            released(height, weights, parameters)
    else:
        raise SystemExit("Choose holds or play")
