"""After CL1959, perturb simulated perception timing around identical drops."""
from pathlib import Path
from time import process_time
import gzip
import json

import numpy as np
from . import soft_contact_score as s, soft_contact_choice as choice


def main():
    t0 = process_time()
    previous = json.loads(gzip.decompress((s.ROOT/"results.json.gz").read_bytes()))["rows"]["desk"]
    base = s.d.draw(np.random.default_rng(195950),512,60,"desk")
    rows = {}
    for variation in (-6,-3,0,3,6,"no_wave"):
        x = base.repeat(1)
        if variation=="no_wave":
            x.params[:,106] = 0.
        else:
            x.delay[:] += variation
        rows[str(variation)] = panel = {}
        for role in ("desk","full","instant"):
            panel[role] = r = s.run(x,role)
            if variation==0:
                assert r==previous[role]
            print(variation,role,s.summary(r)["runs"],flush=True)
    for role in ("desk","full","instant"):
        v = np.array([[r["power"] for r in panel[role]] for panel in rows.values()])
        print("floor",role,[int(np.sum(v.min(axis=0)>=k)) for k in (1,2,3,4)],flush=True)
    s.write("stability",rows,process_time()-t0,
            [Path(__file__),Path(choice.__file__),s.ROOT/"STABILITY.md",s.ROOT/"results.json.gz"])


if __name__=="__main__":
    main()
