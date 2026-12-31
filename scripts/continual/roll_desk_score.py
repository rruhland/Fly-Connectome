"""Evaluate the archival forecast separately from controlled optical perturbations."""
from collections import Counter
import gzip
import json
from time import process_time

from . import roll_desk_archive as archive,roll_desk_panel as panel


def evaluate(name):
    t0 = process_time()
    desk = archive.report()
    desk["windows"] = archive.windows(archive.read()[0])
    native = desk["cases"]["native"]["records"]
    for a,b in zip(native,desk["windows"]["0"]["records"],strict=True):
        assert a["errors"]==b["errors"]
    residuals = [p["residuals"]["errors"] for p in native]
    if name=="pilot":
        out = dict(desk=desk,views=panel.panel(residuals,True))
    elif name=="study":
        scores = {}
        for profile in panel.bank.PROFILES:
            rows = panel.bank.load(profile)["rows"]
            scores[profile] = {k:panel.motion(rows,residuals,k) for k in panel.STRESS}
        negatives = {}
        for k in panel.STRESS:
            count = Counter()
            for r in panel.bank.load("negative")["rows"]:
                samples = panel.perturb(r,residuals,k)
                a,b = panel.observer.completed(samples,r["center"],r["normal"])
                count[r["profile"]+"_ordinary"] += int(a is not None)
                count[r["profile"]+"_fallback"] += int(b is not None)
            negatives[k] = dict(count)
        out = dict(desk=desk,views=panel.panel(residuals),motion=scores,negatives=negatives)
    else:
        raise ValueError("Unknown evaluation")
    return dict(out,cpu=process_time()-t0)


def load(name):
    return json.loads(gzip.decompress((archive.ROOT/f"{name}.json.gz").read_bytes()))


def compare(name,recent):
    saved = load(name)
    for record in (recent,saved):
        del record["cpu"]
        for r in record["views"]["records"]:
            del r["ms"]
    assert recent==saved


if __name__=="__main__":
    import sys
    name = sys.argv[1]
    output = evaluate(name)
    dest = archive.ROOT/f"{name}.json.gz"
    payload = json.dumps(output,allow_nan=False,separators=(",",":"))
    if dest.exists():
        compare(name,output)
    else:
        with dest.open("xb") as stream:
            stream.write(gzip.compress(payload.encode(),mtime=0))
    print(name,load(name)["cpu"])
