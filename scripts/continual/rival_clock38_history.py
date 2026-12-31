"""CL2038. Public time intervals and separate simulator-only challenge diagnostics."""
from pathlib import Path
import gzip
import json
from time import process_time
import sys

import numpy as np

from . import rival_clock38 as arm
from .rival_reversal_encoder import ARCHIVE, TRAIN, games, pins


ROOT = Path("artifacts/cl2038_rival_clock")
PLAN = ROOT / "PROTOCOL.md"
SOURCE = {"joint": TRAIN, "earlier": ARCHIVE, "next": ARCHIVE,
          "carry": ROOT.parent / "cl2028_rival_fresh"}
LOCK = ROOT / "movement.json"
SCORES = ROOT / "development.json"
FINAL = ROOT / "transfer_lock.json"


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def checked(path, files):
    data = json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())
    assert data["pins"] == pins(data["pins"]), path
    files.update({path, *map(Path, data["pins"])})
    return data


def challenge(p, j, f):
    """Independent labels for the audit. Inaccessible to the timing model."""
    far = p["placements"]["delivered"][j]["far_contact"]
    request = p["placements"]["requested"][j]
    near = p["placements"]["delivered"][j-1]["near_contact"]
    def sep(hit, surface):
        return next(e for e in p["events"] if e["time"] > hit["time"]
                    and e["kind"] == "separation" and e["collider"] == surface)
    launch = sep(far, "rival_racket")
    leave = sep(near, "learner_racket")
    proof = request.get("preview", {}).get("reach_certificate", {})
    phase = proof.get("phase_difference_s", proof.get("lead_difference_s"))
    return dict(atlas=proof.get("atlas"), phase=phase,
                asked_before=request["time_s"] < leave["time"], x=abs(f[0]),
                speed=float(np.linalg.norm(launch["velocity"])),
                spin=float(np.linalg.norm(launch["spin"])), lateral=abs(launch["velocity"][0]),
                alternate=request["selected_index"] != 0, lower=bool(request.get("low", {}).get("selected")))


def scan(panel, files, history):
    rows = []
    for i, game in enumerate(games(SOURCE[panel], panel, files)):
        history.begin((panel, i))
        trials = {r["t"]: r for r in game["trials"]}
        offset = 0
        for p in game["points"]:
            obs = p["obs"]
            requests = [r for r in game["requests"] if offset <= r["tick"] < offset+len(obs)]
            end = -1
            for j, (prior, current) in enumerate(zip(requests, requests[1:]), 1):
                at, cue = prior["recovery"]+8-offset, current["tick"]-offset
                assert end < at < cue
                trial = trials[at+offset]
                sample = arm.Interval(history, trial["guess"])
                start = prior["tick"]+1-offset
                for k in range(start, cue+1):
                    paid, ball = obs[k][:2]
                    sample.observe(k-at, paid, ball)
                    if sample.first is not None:
                        end = k
                        break
                assert len(sample.records) == 2 and sample.first is not None
                delivered = p["placements"]["delivered"][j]
                rows.append(dict(index=[i, p["point_index"], j], first=sample.first,
                    missing=any(x is None for t, x, pred in sample.records),
                    schedule=sample.schedules(), payment=sample.records[1][0],
                    win=delivered["near_landed"], touch=bool(delivered["near_contact"]),
                    pressure=challenge(p, j, current["choice"]["f"]) if panel != "joint" else None))
            offset += len(obs)
    return rows


def evaluate(panel, files):
    files.update([Path(__file__), PLAN, Path(arm.__file__), Path(games.__code__.co_filename)])
    acquired = arm.Histories([arm.Clock(), arm.Clock(True)])
    practice = scan("joint", files, acquired)
    stream = arm.Histories(acquired.models["carry"])
    panels = ("earlier", "next", "carry")
    for roster in panels[:panels.index(panel)+1]:
        rows = scan(roster, files, stream)
    return rows, len(practice)


def score(rows):
    def part(group, phase):
        if not group:
            return None
        out = {}
        for role in arm.ROLES:
            errors, spans = [], []
            for r in group:
                stamp, lead, width = r["schedule"][role][phase]
                errors.append(abs(r["first"]-stamp-lead))
                spans.append(width)
            out[role] = dict(mae=float(np.mean(errors)), coverage=float(np.mean(np.less_equal(errors, spans))),
                             width=float(np.mean(spans)), within4=int(np.sum(np.less_equal(errors, 4.))))
        return dict(n=len(group), clocks=out)
    early = [r for r in rows if r["index"][0] < 5]
    return dict(missing=sum(r["missing"] for r in rows), forecast=part(rows, 0), paid=part(rows, 1),
                initial=part(early, 0), initial_paid=part(early, 1))


if __name__ == "__main__":
    files = set()
    panel = sys.argv[1]
    if panel == "carry":
        checked(FINAL, files)
    records, n = evaluate(panel, files)
    report = score(records)
    save(ROOT/f"history-{panel}.json", dict(rows=records, n=n, score=report,
         pins=pins(files), cpu=process_time()))
    print(n, report["forecast"], report["paid"])
