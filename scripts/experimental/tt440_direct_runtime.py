"""Measure and verify the existing exact packed RGB path on current direct policies."""
from argparse import ArgumentParser
from contextlib import nullcontext
from hashlib import sha256
from multiprocessing import Value
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from . import tt437_terminal_learning as run
from . import tt54_training_speedups as speed
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read, _write

ROOT=Path("artifacts/tt440_direct_runtime")


def time_games(variant,core):
    ROOT.mkdir(exist_ok=True)
    course=run.course
    with (speed.enabled() if variant=="packed" else nullcontext()):
        course.world_init([core],Value("i",0))
        world=course.WORLD
        camera=world[1][0]
        actual=camera.capture
        deck=run.seal()["validation"]
        weights=_read(run.SEED_MAP)["weights"]
        lessons=_read(run.ROOT/"model.json")["lessons"]
        results=[]
        for i in [1,11,0]:
            card=deck["assessment"][i]
            pixels=sha256()
            def capture():
                frame=actual()
                for view in ("left","right"):
                    pixels.update(frame[view].tobytes())
                return frame
            start=perf_counter()
            with patch.object(camera,"capture",capture):
                game,_=run.game(world,card,deck["shots"][str(card["id"])],weights,lessons)
            result=dict(id=card["id"],own=game["own"],far=game["far"],ticks=game["ticks"],cpu_s=game["cpu_s"],
                        wall_s=perf_counter()-start,pixels=pixels.hexdigest(),
                        actions=digest_json(game["actions"]),events=digest_json(game["events"]),
                        placements=digest_json(game["placements"]))
            results.append(result)
            print(variant,result["id"],result["cpu_s"],flush=True)
        _write(ROOT/f"{variant}.json",dict(renderer=type(camera).__name__,hardware=getattr(camera,"hardware",None),
               fallback=getattr(camera,"fallback",None),points=results))


def report():
    baseline=_read(ROOT/"stock.json")
    packed=_read(ROOT/"packed.json")
    for a,b in zip(baseline["points"],packed["points"],strict=True):
        assert all(a[k]==b[k] for k in ("id","own","far","ticks","pixels","actions","events","placements"))
    _write(ROOT/"comparison.json",dict(games=len(packed["points"]),pixel_action_physics_parity=True,
           cpu_ratio=sum(a["cpu_s"] for a in packed["points"])/sum(a["cpu_s"] for a in baseline["points"]),
           wall_ratio=sum(a["wall_s"] for a in packed["points"])/sum(a["wall_s"] for a in baseline["points"])))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("variant",choices=["stock","packed","report"])
    cli.add_argument("--core",type=int,default=3)
    args=cli.parse_args()
    if args.variant=="report":
        report()
    else:
        time_games(args.variant,args.core)
