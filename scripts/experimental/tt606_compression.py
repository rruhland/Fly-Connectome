"""Diagnostic upper bound on copying the timing of a physically successful correction."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt603_finish as old
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

A = old.A
ROOT = Path("artifacts/tt606_compression")
PLAN = ROOT/"protocol.json"
SEGMENTS = {"exact":(1,1,1,1,1), "one":(5,), "two":(2,3)}
N = 20


def compress(tape, lengths):
    """Preserve cumulative signed displacement at each knot on all five arm axes."""
    if len(tape) != N or sum(lengths)!=5 or min(lengths)<1:
        raise ValueError("Invalid stroke or timing")
    out = np.array(tape,dtype=float)
    if out.shape!=(N,6) or not np.isfinite(out).all() or np.max(np.abs(out))>.80000001:
        raise ValueError("Invalid controls")
    i = 0
    for size in lengths*(N//5):
        out[i:i+size,:5] = out[i:i+size,:5].mean(axis=0)
        i += size
    return out


def design():
    ROOT.mkdir(exist_ok=True)
    cases = _read(old.PLAN)["held"]
    pins = [Path(__file__),Path(A.__file__),old.PLAN,Path(old.__file__)]
    pins.extend(old.archive.output(c,"half") for c in cases)
    pins.extend(Path(c["source"]) for c in cases)
    plan = dict(cases=cases,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in pins},
                scope="Previously enriched TT603 later balls, TT503 prefix. Training diagnosis with privileged access "
                      "to the actual assisted tape for this same receive. No deployed policy or exam.",
                roles={k:list(v) for k,v in SEGMENTS.items()},clocks=N,
                gate="Require >=13/16 legal with exact tape. Advance coarsest compressed form with at least "
                     "12/16 legal and >=7/8 earlier paid preserved. Otherwise stop simple timing compression.")
    if PLAN.exists() and plan!=_read(PLAN):
        raise ValueError("Changed protocol")
    _write(PLAN,plan)


def snapshot(c,z):
    a = z["cut"]["t"]
    k = dict(c,origin=c["source"],point=0,early=a,late=a+1,arrival=c["arrived"])
    P = A.skill.P.Player
    with (patch.object(A,'grade_record',lambda f,j: old.archive.G.point(f)),
          patch.object(A.skill.P,'Player',lambda _:P("stock"))):
        s = A.snapshot(k)
    if not old.usable(z) or not s or s["cut"]["prefix"]!=digest_json(z["actions"][:a]):
        raise ValueError("Different original approach")
    if any(s["cut"][v]!=z["cut"][v] for v in ("x","q","ref","u")):
        raise ValueError("Public cue changed")
    return k,s


def evaluate(c):
    z = _read(old.archive.output(c,"half"))
    k,s = snapshot(c,z)
    a = s["cut"]["t"]
    tape = z["actions"][a:a+N]
    result = dict(id=c["id"],source=z["original"],assisted=z["graded"],
                  prefix_cpu=s["prefix_s"],protocol=_hash(PLAN),roles={})
    for role,lengths in SEGMENTS.items():
        actions = compress(tape,lengths)
        with patch.object(A.skill,"direct",old.Handoff(actions,None)):
            r = A.branch(k,"coach",None,{"coach":None},s)
        grade = r["target"]
        if not r["scorable"] or grade!=A.receipts.pair_result(r,c["leg"]) or grade["incoming"]!=c["arrived"]:
            raise ValueError("Unmatched target")
        until = next((i for i,v in enumerate(r["public_suffix"][:N])
                      if v["x"] is not None and v["x"][4]>.85),min(N,len(r["actual_suffix"])))
        if not np.array_equal(r["actual_suffix"][:until],actions[:until]):
            raise ValueError("Changed intervention")
        if role=="exact":
            if grade["legal"]!=z["graded"]["legal"]:
                raise ValueError("Exact tape did not reproduce the coached score")
            if A.receipts.prefix_digest(r["events"],a+until)!=A.receipts.prefix_digest(z["events"],a+until):
                raise ValueError("Changed native prefix")
        out = ROOT/f'{c["id"]}-{role}.json.gz'
        _write(out,dict(r,protocol=_hash(PLAN),role=role,id=c["id"]))
        result["roles"][role]=dict(grade,sha256=_hash(out),clocks=until,cpu=r["cpu_s"],
                                  rms=float(np.mean((actions[:until,:5]-np.asarray(tape)[:until,:5])**2)**.5))
    return result


def check():
    p = _read(PLAN)
    if any(_hash(Path(f))!=v for f,v in p["pins"].items()):
        raise ValueError("Practice inputs changed")
    return p


def run(part):
    p = check()
    A.S.C.worker([part])
    for c in p["cases"][part::3]:
        dest = ROOT/f'{c["id"]}.json'
        if dest.exists():
            if _read(dest)["protocol"]!=_hash(PLAN):
                raise ValueError("Stale trial")
            continue
        start = process_time()
        with patch.object(A.S.M.C.core,"draw",A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            result = evaluate(c)
        result["cpu"] = process_time()-start
        _write(dest,result)
        print(c["id"],c["paid"],[v["legal"] for v in result["roles"].values()],round(result["cpu"],2),flush=True)


def report():
    rows = []
    for c in check()["cases"]:
        z = _read(ROOT/f'{c["id"]}.json')
        assert z["source"]["legal"]==c["paid"] and z["protocol"]==_hash(PLAN)
        for role,v in z["roles"].items():
            f = ROOT/f'{c["id"]}-{role}.json.gz'
            assert _hash(f)==v["sha256"]
            r = _read(f)
            assert r["target"]==A.receipts.pair_result(r,c["leg"]) and r["target"]["incoming"]==c["arrived"]
            assert all(v[k]==n for k,n in r["target"].items())
        rows.append(z)
    stats = {}
    for role in SEGMENTS:
        outcomes = [r["roles"][role] for r in rows]
        stats[role] = dict(legal=sum(y["legal"] for y in outcomes),
                           answered=sum(y["powered"] for y in outcomes),
                           following=sum(y["next_legal"] is True for y in outcomes),
                           repaired=sum(y["legal"] and not r["source"]["legal"] for y,r in zip(outcomes,rows)),
                           kept=sum(y["legal"] and r["source"]["legal"] for y,r in zip(outcomes,rows)),
                           mean_command_error=float(np.mean([y["rms"] for y in outcomes])))
    advance = next((role for role in ("one","two") if stats["exact"]["legal"]>=13
                    and stats[role]["legal"]>=12 and stats[role]["kept"]>=7),None)
    _write(ROOT/"summary.json",dict(protocol=_hash(PLAN),scores=stats,advance=advance,cpu=sum(r["cpu"] for r in rows)))
    print(stats,advance)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("stage",choices=("design","run","report"))
    cli.add_argument("--part",type=int,choices=range(3),default=0)
    args = cli.parse_args()
    if args.stage=="run":
        run(args.part)
    else:
        {"design":design,"report":report}[args.stage]()
