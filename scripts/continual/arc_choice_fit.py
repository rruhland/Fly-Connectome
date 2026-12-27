"""CL1863. Build an action memory from public paired simulations in CL1853."""
from pathlib import Path

import numpy as np

from . import arc_choice as policy, arc_credit_score as reader

ROOT = Path("artifacts/cl1863_arc_choice")
FIT = ROOT/"memory.json.gz"
CUES = reader.VISIBLE/"generation.json.gz"
STEP = 360./4096.


def key(row):
    return policy.peak.ready(row["local_body"], np.asarray(row["prefix"]["origin"][1:4])/STEP)


def lesson(row):
    tape = [(t["obs"]["now"]*1000.,t["encoder"],t["stopped"]) for t in row["trace"]]
    return policy.observe(row["detections"],tape)


def data(files):
    flags = reader.read(CUES)["first"]
    for name,(count,width) in reader.SIZE.items():
        for g in range(count):
            records = []
            for i in range(g*width,(g+1)*width):
                paths = reader.paths(name,i)
                a,b = paths["ordinary"],paths["cyclic"]
                if name=="original" and flags[i] is None:
                    # CL1853 reissued the entire tape and proved identity.
                    b = a.with_name(f"prior-{i%24}.json.gz")
                files.extend((a,b))
                x,y = reader.read(a)[0],reader.read(b)[0]
                assert x["seed"]==y["seed"]
                np.testing.assert_array_equal(key(x),key(y))
                records.append((key(x),dict(landing=lesson(x),governed=lesson(y))))
            yield records


def inputs():
    return [ROOT/"PROTOCOL.md", Path(__file__), CUES, reader.VISIBLE/"play.json.gz",
            *(Path(m.__file__) for m in (policy,reader,policy.peak,policy.sensor,policy.sensor.arc,
                                         reader.opening_replay))]


def main():
    files = inputs()
    records = list(data(files))
    models = {}
    for channel in ("balance", "height"):
        histories = [[(k, {role:o[channel] for role,o in d.items()}) for k,d in batch]
                     for batch in records]
        x, y = policy.fit(histories)
        models[channel] = dict(x=x,y=y)
        print(channel,len(y),np.unique(y, return_counts=True))
    reader.write(FIT,files,models=models)


if __name__=="__main__":
    main()
