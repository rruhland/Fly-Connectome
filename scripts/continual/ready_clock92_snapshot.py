"""Exploratory CL2092. What if the buffer snapshot predates the body read?"""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from unittest.mock import patch

from . import ready_clock92_score as score
from .ready_clock92_panel import ROOT,source,active,sim,pins,ROOMS,settings


def early(p,camera,j,model,history):
    clock = sim.Cadence("ready",j)

    class Prior(sim.Rolling):
        def take(self,now,samples):
            # Only change the acquisition of frames on an actual exchange.
            # Leave the post-expiry optical witness on its regular clock.
            if now==clock.now and now<2.-1.e-8:
                now -= clock.duration
            return super().take(now,samples)

    with patch.object(sim,"Rolling",Prior),patch.object(sim,"Cadence",return_value=clock):
        row,updated = sim.play(p,camera,"ready",j,model,history)
    return row,updated


def count(rows):
    frames = during = wrist = pending = 0
    for row in rows:
        if not row["record"]:
            continue
        for s in active.reader.parse(row["record"]).steps:
            o = s.observation
            if not s.receipt:
                continue
            for f in o.frames:
                frames += 1
                during += int(f.processed>o.start)
                if f.wrist:
                    wrist += 1
                    pending += int(f.wrist_processed>o.start)
    return dict(frames=frames,side_during=during,wrist=wrist,wrist_during=pending)


def series(mode,i,model):
    params,camera,_ = source.play.practice.prepare(mode+"-same",i)
    memory = active.Curve()
    rows = []
    for j,p in enumerate(params):
        before = asdict(memory)
        row,memory = early(p,camera(j),j,model,memory)
        rows.append(dict(row,i=i,j=j,before=before,after=asdict(memory)))
    return rows


def study(mode,model,checks,write):
    newer,older = [],[]
    for i in range(ROOMS[mode]):
        source_file = ROOT/f"{mode}-{i}.json.gz"
        raw = json.load(gzip.open(source_file))
        assert raw["pins"]==checks
        path = ROOT/f"early-{mode}-{i}.json.gz"
        result = series(mode,i,model)
        data = json.dumps(result,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
        if write and not path.exists():
            with path.open("xb") as f:
                f.write(gzip.compress(data,mtime=0))
        assert gzip.decompress(path.read_bytes())==data
        params,_,_ = source.play.practice.prepare(mode+"-same",i)
        new,old = raw["groups"]["ready"],json.loads(data)
        for rows in (new,old):
            score.validate(rows,params,model,False)
        newer.extend(new)
        older.extend(old)
        print(mode,i,flush=True)
    before = count(older)
    assert not (before["side_during"] or before["wrist_during"])
    return dict(early=score.summary(older),early_coverage=before,refreshed_coverage=count(newer),
                refreshed_minus_early=score.contrast(newer,older))


def main():
    import cv2
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Require assertions")
    model,checks = settings(),pins()
    output = {mode:study(mode,model,checks,args.record) for mode in ROOMS}
    output["pins"] = source.delivery.pins({Path(__file__),Path(score.__file__),ROOT/"SNAPSHOT.md"})
    path = ROOT/"snapshot.json"
    data = (json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    if args.record and not path.exists():
        with path.open("xb") as f:
            f.write(data)
    assert path.read_bytes()==data


if __name__=="__main__":
    main()
