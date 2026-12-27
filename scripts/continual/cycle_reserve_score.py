"""CL1798. Audit development records and run one centered repeat screen per setup."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import cycle_reserve as study, cycle_reserve_model as model

ROOT = study.ROOT


def main():
    output = ROOT / "results.json.gz"
    if output.exists():
        raise FileExistsError(output)
    files = {ROOT/"PROTOCOL.md", Path(__file__), Path(study.__file__), Path(model.__file__),
             Path(model.cycle.__file__)}
    panels, models = {}, []
    for key in (1787, 1774, 1765):
        rows = []
        for i, (old, item) in enumerate(study.panel(key, files)):
            rows.append(study.audit(old, item))
            if key == 1765 or (key == 1787 and not i % 4):
                result = model.screen(np.asarray(old["film"]["params"]))
                models.append(dict(seed=item["seed"], panel=key, **result))
                print(item["seed"], round(process_time(), 2), flush=True)
        panels[key] = dict(rows=rows, stats=study.summary(rows))
    summary = {}
    for key in (1787, 1765):
        summary[key] = {}
        for law in model.LAWS:
            laws = [r["laws"][law] for r in models if r["panel"] == key]
            summary[key][law] = dict(n=len(laws), **{k: sum(v[k] >= 1 for v in laws)
                                                     for k in ("point", "window", "slope")},
                                     integer=sum("witness" in v for v in laws),
                                     quiet=sum(v.get("witness", {}).get("quiet", False) for v in laws))
    pins = {str(p.relative_to(Path.cwd()) if p.is_absolute() else p): sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}
    result = dict(panels=panels, setups=models, totals=summary, cpu=process_time(), pins=pins)
    print(summary)
    data = json.dumps(result, allow_nan=False, default=lambda v: v.tolist()).encode()
    with output.open("xb") as stream:
        stream.write(gzip.compress(data, mtime=0))


if __name__ == "__main__":
    main()
