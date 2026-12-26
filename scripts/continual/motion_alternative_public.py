"""CL1494. Separate first-revision inputs from assisted action labels."""
import gzip
import json

import numpy as np

from .motion_alternative import ROOT, cpu_time, history


def prefix(trace, start):
    """Cut at the first revision or stop. Keep public observations only."""
    rows = []
    for j, t in enumerate(trace):
        if t["stopped"]:
            break
        entry = dict(tick=j-start, obs=t["obs"], encoder=t["encoder"], issued=t["issued"])
        rows.append(entry)
        if t["started"] and history.revisions([t]).get("revision1") == 0:
            entry["cue"] = {k:t["choice"][k] for k in ("h", "ratio", "body")}
            entry["cue"]["incoming"] = t["effect"]["request"]["incoming"]
            break
    return rows


def export():
    public, offsets = {}, {}
    data = json.loads((ROOT/"results.json").read_bytes())["data"]
    for panel, directory in history.PATHS.items():
        raw = {}
        for g in range(4):
            path = ROOT.parent/directory/f"vision/local/part-{g}.json.gz"
            with gzip.open(path) as f:
                raw.update({r["seed"]:r["trace"] for r in json.load(f)[:8]})
        public[panel], offsets[panel] = {}, {}
        for r in data[panel]["rows"]:
            seed = str(r["seed"])
            trace = raw[r["seed"]]
            start = next(j for j, t in enumerate(trace) if t["started"])
            rows = prefix(trace, start)
            if r["cut"] is None:
                assert "cue" not in rows[-1]
                public[panel][seed], offsets[panel][seed] = rows, {}
                continue
            assert "cue" in rows[-1] and rows[-1]["tick"] == r["cut"]-r["start"]
            public[panel][seed] = rows
            change = {}
            archived = np.array(r["options"]["archived"]["pitch"])
            for key in ("first", "common", "exchange"):
                shift = np.array(r["options"][key]["pitch"])-archived
                assert np.all(shift[:rows[-1]["tick"]] == 0)
                change[key] = shift[rows[-1]["tick"]:].tolist()
            offsets[panel][seed] = change
    return public, offsets


if __name__ == "__main__":
    for name, obj in zip(("public", "offsets"), export(), strict=True):
        body = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
        (ROOT/f"{name}.json.gz").write_bytes(gzip.compress(body, mtime=0))
    print(cpu_time())
