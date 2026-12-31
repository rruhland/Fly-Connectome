"""CL2113. Prepare disjoint native arrival cuts for offline training and grading."""
from pathlib import Path
import sys
import numpy as np

from . import high_crown110_probe as archive
from .high_crown110_probe import old, match, sample, fit, save, checked

ROOT = Path("artifacts/cl2113_high_drive")
PLAN = ROOT/"PROTOCOL.md"
TRAIN = ROOT/"approaches.json.gz"
VALID = ROOT/"validation.json.gz"
PANELS = {
    "reserve":(ROOT.parent/"cl2100_rally_random","frozen"),
    "recent_hold":(ROOT.parent/"cl2095_rally_continuation","frozen"),
    "field_hold":(ROOT.parent/"cl2077_rival_field","frozen"),
    "stride_hold":(ROOT.parent/"cl2063_rival_stride","frozen"),
}


def series(court, files, stage):
    fitted = sample.high.load(files)
    bank = old.high.load(files)
    if stage=="validation":
        seen = {r["flight"] for r in checked(TRAIN,files)["rows"]}
        for row,state,_ in sample.cases(court,files,PANELS,bank,fitted):
            yield row,state,None,row["flight"] not in seen
    elif stage=="practice":
        previous = checked(fit.TRAIN,files)["rows"]
        results = [r for name in ("practice","transfer") for r in checked(archive.FILES[name],files)["rows"]]
        def prior():
            for row in previous:
                yield row,fit.state(row)
            for row,s,_ in sample.cases(court,files,sample.SEALED,bank,fitted):
                yield row,s
        for (row,state),result in zip(prior(),results,strict=True):
            assert row["index"]==result["index"]
            yield row,state,result,True
    else:
        raise ValueError(stage)


def run(stage):
    from scripts.experimental import tt29_partner_fast as fast, tt29_rally_physics as physics
    files={PLAN,Path(__file__),Path(fast.__file__),Path(physics.__file__),Path(fit.__file__),
           Path(archive.__file__),Path(old.__file__),Path(sample.__file__)}
    if stage=="validation":
        lock = ROOT/"LOCK.md"
        expected = {s[66:]:s[:64] for s in lock.read_text().splitlines() if s[64:66]=="  "}
        assert len(expected)>=4 and fit.pins(expected)==expected
        files.add(lock)
    rows,seen,excluded=[],set(),[]
    with match.native(files) as court:
        flight = fast.NativeBallFlight(court.native)
        for row,s,result,outside in series(court,files,stage):
            if not outside or row["flight"] in seen:
                excluded.append(dict(index=row["index"], flight=row["flight"], practice=not outside))
                continue
            seen.add(row["flight"])
            if result is not None:
                baseline = result["results"]["held"]["grades"][0]
            else:
                held = match.env.fixed(np.array(row["tape"]))
                baseline = court.run(s,{"hold":held},heights=(0.,))["hold"]["grades"][0]
                if row["index"][0]!="stride_hold":
                    assert baseline["win"] == row["landed"]
            a = court.native
            court.body.restore(s,a,court.hand,court.long)
            path = flight.path(a.ball,a.velocity,a.spin,1,horizon=1.)
            align = np.linalg.norm(path[:,1:4]-baseline["approach"][1:4],axis=1)
            assert np.min(align) < .008
            code = {k:row[k] for k in ("index","flight","f","ref","tape","packet","limits")}
            fault = result is not None and not baseline["win"] and (result["signal"] or {}).get("kind")==0
            rows.append(dict(**code, state={k:v.tolist() for k,v in s.items()}, base=baseline,
                             fault=fault, path=path.tolist(), alignment_mm=float(np.min(align)*1000.)))
    print(len(rows),len(excluded),sum(r["fault"] for r in rows),sum(r["base"]["win"] for r in rows))
    save(TRAIN if stage=="practice" else VALID, files, rows=rows,excluded=excluded)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1])
