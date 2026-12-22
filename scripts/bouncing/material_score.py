"""Vision 07. Paired re-rendering without giving the tracker color or masks."""
import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .appearance import Appearance

ROOT = Path("artifacts/real_bouncing/vision07")
COLORS = dict(green=(.08,.98,.24,1.), white=(.97,.97,.97,1.),
              violet=(.47,.06,.94,1.), absent=(0.,0.,0.,0.))


def material(world, rgba):
    arena = world.arena
    paint = arena._color_roles
    def override():
        paint()
        arena.model.geom("ball").rgba[:] = rgba
    old = arena.model.geom("ball").rgba.copy()
    try:
        with patch.object(arena, "_color_roles", override):
            return {k: f.copy() for k, f in world.rgb().items()}
    finally:
        arena.model.geom("ball").rgba[:] = old


def summary(rows, absent=False):
    if absent:
        return dict(n=len(rows), false=sum(p is not None for _, p in rows))
    scored = [(r, p) for r, p in rows if r is not None and not r.clipped and r.area >= 12]
    diffs = [(float(np.linalg.norm(p[:2]-r.center)), abs(float(p[2]-r.radius)))
             for r, p in scored if p is not None]
    matched = [d for d in diffs if d[0] <= 3]
    return dict(n=len(scored), excluded=len(rows)-len(scored), match=len(matched),
                miss=len(scored)-len(diffs), far=len(diffs)-len(matched),
                matched_center_radius_mae=np.mean(matched, axis=0).round(4).tolist()
                if matched else None)


def evaluate(dev, *, rescue=False, lighting=False):
    from scripts.experimental.tt1061_wrist_bounce import WristWorld
    from scripts.experimental.tt29_vision import ball_pixels
    scores = defaultdict(list)
    variants = ("ellipse", "rescue") if rescue else ("circle", "ellipse")
    first = 11201 if rescue else 8901
    if lighting:
        variants,first = ("rescue","dim"),13741
    levels = (1.,.3) if lighting else (1.,)
    with closing(WristWorld()) as world:
        for seed in ([472] if dev else range(first, first+8)):
            world.reset(seed)
            rng = np.random.default_rng(seed)
            models = {}
            for t in range(32):
                if t % 2:
                    frames = {"orange": {k: f.copy() for k, f in world.rgb().items()}}
                    ref = {k: ball_pixels(f) for k, f in frames["orange"].items()}
                    for name, rgba in COLORS.items():
                        frames[name] = material(world, rgba)
                    frames["switch"] = frames[("orange","green","white","violet")[t//8]]
                    for name, pair in frames.items():
                        for k, frame in pair.items():
                            for level in levels:
                                bgr = frame[:,:,::-1].copy()
                                if level!=1.:
                                    bgr = np.rint(bgr*level).astype(np.uint8)
                                for variant in variants:
                                    tag = (k, variant, name)
                                    if lighting:
                                        tag = (str(level),*tag)
                                    if tag not in models:
                                        models[tag] = Appearance(ellipses=variant!="circle",
                                            rescue=variant in ("rescue","dim"),dim=variant=="dim")
                                    pred = models[tag].locate(bgr)
                                    scores[tag].append((ref[k], pred))
                if world.step(np.r_[rng.uniform(-.12,.12,5),0.]):
                    break
    return {"/".join(key): summary(rows, key[-1]=="absent") for key, rows in sorted(scores.items())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--rescue", action="store_true")
    variant.add_argument("--lighting", action="store_true")
    args = parser.parse_args()
    data = evaluate(args.dev, rescue=args.rescue,lighting=args.lighting)
    for key, row in data.items():
        print(key, row.get("match", row.get("false")), "/", row["n"])
    root = ROOT.parent/"vision08" if args.rescue else ROOT
    if args.lighting:
        root = ROOT.parent/"vision11"
    target = root/("dev.json" if args.dev else "test.json")
    target.write_bytes((json.dumps(data, indent=2, allow_nan=False)+"\n").encode())
