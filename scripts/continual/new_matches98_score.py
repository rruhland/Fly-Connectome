"""CL2098. Commissioning reports, separate from draws and future match enrollment."""
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import new_matches98 as feed
from .new_matches98_native import ROOT, OUTPUT, PROBES, PLAN, pins

REF = Path("artifacts/tt25/recorded-secondary-reference.json")
SUMMARY = ROOT/"summary.json"
# Published TT301 median vectors rounded here. No launch files consumed.
OPPOSITE = [.06, -1.16, .4293, -.1176, 5.01, 1.4425, -38.719, -1.948, -.742]
ORIGINAL = [.1313, -1.4013, .332, -.2308, 5.2964, 2.0105, -22.86, -.861, -3.449]


def quantiles(values):
    if len(values) == 0:
        return None
    return np.percentile(values, [0,10,50,90,100], axis=0).tolist()


def release(rows):
    x,y,z,vx,vy,vz,wx,wy,wz = rows.T
    # Frozen diagnostic on each launch. Straight horizontal motion ratio at
    # 0.85 m on the far half. No interpolation of actual game outcomes.
    projected = x+(.85-y)*vx/vy
    return dict(n=len(rows), axes=quantiles(rows), speed=quantiles(np.linalg.norm(rows[:,3:6],axis=1)),
                spin=quantiles(np.linalg.norm(rows[:,6:], axis=1)), projected=quantiles(projected),
                outside_projection=int((abs(projected)>.7625).sum()),
                correlation=np.corrcoef(rows.T).tolist())


def pool():
    base = feed.Source(2098, 65536)
    raw = np.array([feed.proposal(np.random.Generator(np.random.PCG64(base.address(i,0)+3)))
                    for i in range(32768)])
    masks = {w:np.array([feed.eligible(q,w) for q in raw]) for w in feed.WINDOWS}
    strict, wider, shell = masks.values()
    if not np.array_equal(strict | shell,wider) or (strict & shell).any():
        raise ValueError("Non-nested envelopes")
    disordered = raw[strict].copy()
    for j in (3,4,5):
        disordered[:,j] = np.roll(disordered[:,j], j-2)
    np.testing.assert_array_equal(np.sort(raw[strict],axis=0),np.sort(disordered,axis=0))
    return dict(proposals=len(raw), axes=feed.FIELDS, summaries={window:release(raw[mask])
                for window,mask in masks.items()}, outside_by_axis=(
                (raw[:,:6] <= feed.LO)|(raw[:,:6] >= feed.HI)).sum(axis=0).tolist(),
                shell_axes=((raw[shell,:6] <= feed.LO)|(raw[shell,:6] >= feed.HI)).sum(axis=0).tolist(),
                shuffled=release(disordered))


def uniqueness():
    base = feed.Source(2098,65536)
    keys = [(i, 0) for i in range(base.starts)]+[(i, j) for i in range(0,65536,32) for j in (1,2,65535)]
    seen, draws, identities = set(), [], set()
    attempts = []
    for i,j in keys:
        c,q,n = base.draw(i,j)
        f = feed.fingerprint(q)
        ids = {c["id"], c["seed"], c["reply_seed"], base.address(i,j)+3}
        if (len(ids) != 4 or not identities.isdisjoint(ids) or f in seen or
                not feed.inside([q[key] for key in feed.FIELDS])):
            raise ValueError("Draw duplicated or outside bounds")
        draws.append(feed.digest([c,q,n]))
        seen.add(f)
        identities.update(ids)
        attempts.append(n)
    for (i,j), old in zip(reversed(keys),reversed(draws), strict=True):
        if feed.digest(base.draw(i,j)) != old:
            raise ValueError("Order-dependent generator")
    return dict(first=base.starts, continuations=len(keys)-base.starts, fingerprints=len(seen),
                identities=len(identities), attempts=quantiles(attempts),
                mean_attempts=float(np.mean(attempts)), digest=feed.digest(draws))


def wilson(k,n):
    if n < 1:
        return None
    z = 1.95996398454
    center = (k+.5*z*z)/(n+z*z)
    d = z*np.sqrt(k*(n-k)/n+.25*z*z)/(n+z*z)
    return [float(center-d),float(center+d)]


def openings(rows):
    requested, received, lines, labels = [], [], [], Counter()
    fallback = standby = len_landed = legal = 0
    for r in rows:
        p = r["point"]
        if p["opening_count"] != 0 or p["point_index"] != 0:
            raise ValueError("Expected one zero-credit opening")
        requests = p["placements"]["requested"]
        offered = p["placements"]["delivered"]
        legal += any(e["kind"]=="legal_return" and e["side"]==1 for e in p["events"])
        if requests:
            req = requests[0]
            requested.append(req["target"])
            fallback += req.get("selected_index") not in (None,0)
        if not offered:
            labels[p["terminal"].get("reason", p["terminal"]["kind"])] += 1
            continue
        r = offered[0]
        b,f = r["near_bounce"],r["far_contact"]
        standby += r["near_contact"] is not None
        len_landed += bool(r["near_landed"])
        x,y,_ = b["ball"]
        v = b["velocity"]
        received.append([x,y,abs(v[1]),np.linalg.norm(v),np.linalg.norm(b["spin"]),
                         b["time"]-f["time"], b["time"], np.degrees(np.arctan2(v[0], -v[1]))])
        line = r["receive_line"]
        if line:
            lines.append([*line["xyz"], *line["velocity"]])
    x = np.array([r[0] for r in received])
    return dict(n=len(rows), legal_opening=legal, requests=len(requested), availability=len(received),
                wilson=wilson(len(received),len(rows)), no_feed=dict(labels), first_request=quantiles(requested),
                first_fallback=fallback, first_bounce=quantiles(received), lines=len(lines),
                line=quantiles(lines), lanes=[int((x<-.075).sum()),int((abs(x)<=.075).sum()),
                int((x>.075).sum())], stationary_contacts=standby, stationary_landed=len_landed)


def check(data):
    if pins(data["pins"]) != data["pins"]:
        raise ValueError("Changed native inputs")
    assigned = [(s,i,*s.serve(i,0)) for i in range(PROBES[0].starts) for s in PROBES]
    if data["commitment"] != feed.digest([(c,q) for s,i,c,q in assigned]):
        raise ValueError("Mismatch with pre-play commitment")
    rows = data["rows"]
    if not 0 < len(rows) <= len(assigned):
        raise ValueError("Incomplete practice history")
    for j,(r,(s,i,c,q)) in enumerate(zip(rows,assigned[:len(rows)],strict=True)):
        p = r["point"]
        if (r["i"], r["window"], p["card"], p["shot"], p["placements"]["card"]) != (i,s.window,c,q,c):
            raise ValueError("Off-stream practice")
        if j<16:
            proof = r["proof"]
            if proof["placements"] != feed.digest(p["placements"]) or proof["events"] != feed.digest(p["events"]):
                raise ValueError("Mismatched witness")
            if proof["steps"] != len(p["actions"]) or proof["count"]["closing"] != p["closing_count"]:
                raise ValueError("Incomplete witness")
        if any(any(u) for u in p["actions"]):
            raise ValueError("Stationary probe changed")
    report = {}
    for source in PROBES:
        block = [r for r in rows if r["window"] == source.window]
        report[source.window] = dict(all=openings(block), **{w:openings(
            [r for r in block if r["point"]["card"]["exposure"]==w]) for w in ("compact","lateral")})
    first = report["strict"]["all"]
    accepted = len(rows)==len(assigned) and first["availability"]>=.8*first["n"] and min(first["lanes"])>0
    return dict(panels=report, verified=sum("proof" in r for r in rows), commissioned=accepted,
                completed=len(rows), incomplete=len(assigned)-len(rows), cpu=data["cpu"])


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def main():
    t = process_time()
    if sys.argv[1] == "sample":
        files = [PLAN,Path(__file__),Path(feed.__file__),REF,Path("artifacts/tt301_rotated_releases/README.md")]
        result = dict(pool=pool(), uniqueness=uniqueness(), tt301=dict(original=ORIGINAL,opposite=OPPOSITE),
                      tt25=json.loads(REF.read_bytes()), pins=pins(files), cpu=process_time()-t)
        dump(ROOT/"sample.json", result)
        print(result["uniqueness"],result["cpu"])
    elif sys.argv[1] == "native":
        result = check(json.loads(gzip.decompress(OUTPUT.read_bytes())))
        result.update(pins=pins([Path(__file__),PLAN,OUTPUT,ROOT/"sample.json"]), cpu_score=process_time()-t)
        dump(SUMMARY,result)
        print(result["commissioned"], result["verified"], result["cpu"])
    else:
        raise ValueError(sys.argv[1])


if __name__ == "__main__":
    main()
