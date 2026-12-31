"""CL1981. Frozen comparison on chronologically responsive histories."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import speed_curve_experiment as live, speed_curve_panels as design
from . import speed_curve_pilot as development

ROOT = live.p.ROOT
MODES = dict(
    steady=("curve","reset","desk","quick","constant","carry","body_fit","start","first","last",
            "flat","refit","reverse","wrong","raw","shuffled"),
    switch=("curve","reset","desk","constant","carry","body_fit","first","last",
            "flat","refit","reverse","wrong","raw"),
    images=("curve","reset","desk","carry","refit"),
    sparse=("curve","reset","raw","refit","wrong"),
    earlier=("curve","reset","desk","carry"))
FIXED = ("reset","desk","quick","constant")


def stats(rows):
    result = live.old.replay.s.score(rows)
    y = [r["reading"] for r in rows if r["reading"] is not None]
    counts = np.array([sum(a[2]>0 for a in r["arcs"][:2]) for r in y])
    confidence = [r["estimate"][3] for r in rows if "estimate" in r and r["before"]["count"]>0]
    matched = [r for r in rows if "early_measured" in r]
    result.update(complete=len(y),any_turn=int((counts>0).sum()),two=int((counts==2).sum()),
                  late=sum(r["late"] for r in rows),total50=sum(r["strict"] for r in rows),
                  retained=sum(r["before"]["count"]>0 for r in rows),
                  updated=sum(r["after"]["count"]>r["before"]["count"] for r in rows),
                  trust=None if not confidence else np.quantile(confidence,[.1,.5,.9]).tolist(),
                  coast_max=max(r["coast"] for r in rows),
                  final=float(np.mean([np.linalg.norm(r["command"][-1]) for r in rows])),
                  bound=sum(max(map(abs,r["command"][-1]))>=34 for r in rows),
                  endings=dict(Counter(r["reason"] for r in rows)),early=len(matched))
    if matched:
        result.update({k:np.mean([r[k] for r in matched],axis=0).tolist()
                       for k in ("early_measured","early_issued")})
    return result


def summary(games,worlds):
    rows = [x for group in games for x in group]
    labels = sorted({w.group for w in worlds})
    by = {g:stats([x for i,group in enumerate(games) if worlds[i].group==g for x in group]) for g in labels}
    return dict(all=stats(rows),families=by,by_drop=[stats(list(col)) for col in zip(*games,strict=True)])


def inputs():
    prior = live.old.ROOT/"inputs.sha256"
    earlier = {p:d for d,p in (row.split("  ",maxsplit=1) for row in prior.read_text().splitlines())}
    imported = [live,design,development,live.learn,live.p,live.p.bank,live.p.bank.public,live.p.bank.cal]
    paths = [Path(m.__file__) for m in imported]+[Path(__file__),prior,live.old.ROOT/"steady.json.gz",
             ROOT/"PROTOCOL.md",ROOT/"COMPARE.md",ROOT/"calibration-198100.npz",
             live.p.bank.PRACTICE,live.p.bank.PILOT,live.p.SOURCE,
             *[ROOT/f"{k}-{live.DEFAULT}.npz" for k in ("curve","flat","constant")]]
    hashes = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
              for f in paths}
    for name,digest in earlier.items():
        if sha256(Path(name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    return dict(earlier,**hashes)


def run(name):
    gate = "cross" if name=="images" else "paired"
    if gate=="cross":
        import cv2
        cv2.setNumThreads(1)
    t0 = process_time()
    path = ROOT/f"{name}.json.gz"
    if path.exists():
        raise FileExistsError(path)
    hashes = inputs()
    worlds = design.panel(name)
    print(name,*MODES[name],flush=True)
    games,trials = live.play(worlds,MODES[name],gate=gate,sparse=name=="sparse")
    summaries = {k:summary(v,worlds) for k,v in games.items()}
    for k,s in summaries.items():
        a = s["all"]
        print(k,a["armed"],a["powers"],a["runs"],a["total50"],a["strict"],
              [v["powers"] for v in s["families"].values()],round(a["coast"],2),flush=True)
    record = dict(name=name,worlds=list(map(live.old.meta,worlds)),summary=summaries,
                  games=games,cpu=process_time()-t0,trials=trials,fit=live.DEFAULT,pins=hashes)
    with path.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(record,allow_nan=False,separators=(",",":")).encode(),
                                   compresslevel=5,mtime=0))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=list(MODES))
    run(parser.parse_args().panel)
