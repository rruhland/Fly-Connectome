"""CL2088. Capture only already played first-serve prefixes, through the opening cue."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from . import rally_rebuild_teacher as history

ROOT = Path("artifacts/cl2088_rally_serve")
PLAN = ROOT/"PROTOCOL.md"
PANELS = {"earlier": ("cl2017_rival_guarded", "earlier"),
          "next": ("cl2017_rival_guarded", "next"),
          "edge": ("cl2028_rival_fresh", "carry"),
          "later": ("cl2071_rival_renew", "carry")}
DEV = ("earlier","next","edge")


def save(path, files, **values):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    values.update(cpu=history.cpu(), pins=history.pins(files))
    content = json.dumps(values, default=encode, allow_nan=False, sort_keys=True).encode()
    with path.open("xb") as out:
        out.write(gzip.compress(content, mtime=0) if path.suffix==".gz" else content+b"\n")


def checked(path, files):
    d = history.read(path) if path.suffix == ".gz" else json.loads(path.read_bytes())
    assert history.pins(d["pins"]) == d["pins"]
    files.update([path, *map(Path,d["pins"])])
    return d


def read(panel, i, files):
    folder, source = PANELS[panel]
    path = ROOT.parent/folder/f"{source}-{i}.json.gz"
    record = history.read(path)
    assert record["i"] == i
    files.add(path)
    return record


def offer(record):
    game = record["game"]
    p = next(x for x in game["points"] if x["offers"])
    r = game["requests"][0]
    t = r["tick"]-sum(len(x["obs"]) for x in game["points"][:p["point_index"]])
    assert t > 16
    return p,r,t


def capture(panels):
    from . import rival_clearance as witness
    from scripts.experimental import tt1432_long_cut as long
    files = {PLAN, Path(history.__file__), Path(__file__), Path(witness.__file__),
             *(Path(m.__file__) for m in (long,long.P.T,long.P.V,long.P.cache))}
    ready = read(panels[0],0,files)["ready"]
    with witness.court(ready,files) as (w,a,cad,counters):
        m = long.P.T.motor("prior")
        for panel in panels:
            saved = []
            paths = set(files)
            for i in range(24):
                source = read(panel, i, paths)
                assert source["ready"] == ready
                p, _, cue = offer(source)
                a.launch(p["shot"], card=p["card"])
                a.partner.reset(seed=p["card"]["seed"])
                start = max(1, next((k for k,o in enumerate(p["obs"][:cue]) if o[1] and
                            o[1][4] < -.85 and 0. < o[1][1] < .96), cue-1)-1)
                assert not np.any(p["actions"][:start])
                last = None
                for t in range(cue+1):
                    q = a.joints.copy()
                    np.testing.assert_array_equal(q[:5], p["obs"][t][2])
                    if t in (start,cue):
                        ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                        np.testing.assert_allclose(ref[:5],p["obs"][t][3],atol=1.e-10,rtol=0.)
                        args = (np.zeros_like(m.actor.gain), q, last, ref, m.limits[0])
                        cut = long.P.cache._Cut.capture(a, args)
                        saved.append(dict(index=[i,t], state=cut.state, received=cut.received,
                                          q=q,prev=last,ref=ref,latch=long.P.V.table_contact(p["events"], t)))
                    if t == cue:
                        break
                    last = q
                    _,_,end,cap,_ = a.exchange(np.array(p["actions"][t]),w.W.motor.MP.FAR_COMMAND)
                    assert not end and not cap
                assert w.digest_json(a.events) == w.digest_json([e for e in p["events"] if e["step"]<=cue])
            assert len(saved)==48
            path = ROOT/f"prefix-{panel}.npz"
            with path.open("xb") as out:
                np.savez_compressed(out, **{k:np.stack([r[k] for r in saved]) for k in saved[0]})
            save(path.with_suffix(".json"),paths|{path},panel=panel,records=len(saved))
            print(panel, len(saved), history.cpu(), flush=True)


def cases(panels, files):
    for panel in panels:
        path = ROOT/f"prefix-{panel}.npz"
        assert checked(path.with_suffix(".json"), files)["panel"] == panel
        with np.load(path) as data:
            contexts = [dict(zip(data.files, values, strict=True)) for values in
                        zip(*(data[k] for k in data.files), strict=True)]
        for i in range(24):
            source = read(panel, i, files)
            p,r,cue = offer(source)
            start,end = contexts[2*i:2*i+2]
            assert start["index"][0] == i and list(end["index"]) == [i,cue]
            yield [panel,i],p,r,cue,start,end


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    capture(tuple(PANELS))
