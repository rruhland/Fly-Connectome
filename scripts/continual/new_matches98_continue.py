"""CL2098. Exercise the real game loop on spent static practice and its replacement services."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace

from . import new_matches98_native as native, new_matches98_match as match
from . import new_matches98_referee as ref, new_matches98 as feed
from .new_matches98_score import check, dump

ROOT = native.ROOT
SAVED = ROOT/"replacement.json"
PLAN = ROOT/"CONTINUATION.md"


def run():
    t = process_time()
    sys.setrecursionlimit(7800)
    from scripts.experimental import tt462_streak_match as m, tt462_streak_witness as w
    from . import rival_games_native as loop, rival_clearance as court
    files = [PLAN,native.PLAN,native.OUTPUT,Path(__file__),Path(check.__code__.co_filename),
             *(Path(v.__file__) for v in (native,feed,ref,match,loop,loop.audit,m,w,court))]
    if SAVED.exists():
        raise FileExistsError(SAVED)
    data = json.loads(gzip.decompress(native.OUTPUT.read_bytes()))
    check(data)
    openings = {(r["window"],r["i"]):r["point"] for r in data["rows"]}
    panels = {}
    extra = []
    # Bookkeeping adapter only. The first point is a committed zero-command
    # practice tape. Any replacement is played with those same zero commands.
    blank = SimpleNamespace(requests=[],player=SimpleNamespace(memory=SimpleNamespace(n=0)))
    def inactive(*_):
        return SimpleNamespace(begin=lambda direction:None, trials=[],samples=[])
    with ExitStack() as stack:
        audit = set()
        engine = stack.enter_context(court.court(native.READY,audit))
        files.extend(audit)
        for src in native.PROBES:
            plan = ref.schedule(src)
            games = []
            def start(arena,res,env,roi,actor,shot,card,ready,count,j,judge):
                if count or process_time()-t>60:
                    dump(SAVED,dict(incomplete=True,extra=extra))
                    raise RuntimeError("Outside static zero-credit fixture")
                if j==0:
                    result = openings[(src.window,i)]
                else:
                    observer, a,_,_ = engine
                    result = dict(native.stationary(observer,a,card,shot),point_index=j)
                    extra.append(dict(window=src.window,i=i,j=j,point=result))
                    if result["closing_count"]:
                        dump(SAVED,dict(incomplete=True,extra=extra))
                        raise RuntimeError("Unexpected legal return from stationary arm")
                if result["shot"]!=shot or result["card"]!=card:
                    raise ValueError("Unexpected feed in loop")
                return result
            env = (None,None,None,None,m,w,start)
            with match.streams(plan,m,w):
                for i in range(src.starts):
                    g = loop.launch(env,plan,i,native.READY,blank,None,None,inactive)
                    if m.verify_stream(g,plan,i)!=g["returns"]:
                        raise ValueError("Stream mismatch")
                    carried = 0
                    for j,p in enumerate(g["points"]):
                        if (p["card"],p["shot"])!=w.required_serve(plan,i,j):
                            raise ValueError("Witness schedule mismatch")
                        result = w.validate_record(dict(stats=w.native_stats(p["events"])),p,carried)
                        carried = result["closing"]
                    if carried!=g["returns"]:
                        raise ValueError("Witness count mismatch")
                    games.append(g)
            panels[src.window] = ref.history(src,games)
    audit = set()
    with native.independent(audit) as (observer,a):
        for row in extra:
            row["proof"] = observer.replay(a,row["point"],0)
    files.extend(audit)
    outcome = dict(panels=panels,extra=extra,pins=native.pins(files),cpu=process_time()-t)
    dump(SAVED,outcome)
    print(len(extra),outcome["cpu"],{k:v["totals"] for k,v in panels.items()})


if __name__=="__main__":
    run()
