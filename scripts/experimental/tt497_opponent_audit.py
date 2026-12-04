"""Audit the same physical opponent against the frozen TT487 near policy across prospective panels."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt462_streak_witness as witness
from .tt19_view_full_game import digest_json
from .tt489_opponent_coverage import coverage
from .tt4_transfer_trial import _hash, _read, _write

PANELS = [
    ("tt487_teacher_residual","held","residual",False),
    ("tt488_shadow_dagger","assessment","initial",True),
    ("tt489_direct_streaks","assessment","residual",True),
    ("tt494_issued_correction","held","residual",False),
    ("tt496_observed_sequence","held","residual",False),
    ("tt497_earned_rehearsal","held","residual",False),
]


def audit():
    root = Path("artifacts")
    entries, files, landings, misses = [], {}, [], []
    known, starts = set(), set()
    for name, deck, role, streaks in PANELS:
        folder = root/name
        p = _read(folder/"protocol.json")
        cards = p[deck]
        for i,c in enumerate(cards):
            idx = c["id"]
            shape = digest_json({k:v for k,v in p["shots"][str(idx)].items() if k != "id"})
            if idx in starts or shape in known:
                raise ValueError("Overlapping measured starting feed")
            starts.add(idx)
            known.add(shape)
            if streaks:
                tag = "fresh" if role=="initial" else "streak"
                f = folder/f"{tag}-{i:02d}-{role}.json.gz"
                d = _read(f)
                if not d["complete"]:
                    raise ValueError("Censored streak")
                points = d["points"]
            else:
                f = folder/f"held-{idx}-{role}.json.gz"
                points = [_read(f)]
            files[str(f)] = _hash(f)
            if c != points[0]["card"]:
                raise ValueError("Different initial game")
            row = Counter()
            for pt in points:
                s = witness.native_stats(pt["events"])
                witness.verify_draws(pt["card"],pt["placements"])
                outcomes = [b for b in pt["placements"]["delivered"] if b["leg"]>0 and b["near_bounce"]]
                if len(outcomes) != s["answered"]:
                    raise ValueError("Missing physical evidence")
                row.update(eligible=s["near"],answered=s["answered"],no_feed=int(not s["opening_delivered"]),points=1)
                for b in outcomes:
                    a = b["near_bounce"]
                    landings.append([*a["location"][:2],float(np.linalg.norm(a["velocity"]))])
                if s["near"] != s["answered"]:
                    if s["near"]-s["answered"]!=1:
                        raise ValueError("Multiple unanswered legal shots in same point")
                    misses.append(dict(panel=name,start=idx,point=pt["card"]["id"],terminal=s["official_terminal"]))
            entries.append(dict(panel=name,start=idx,width=c["exposure"],**row))
    def summarize(rows):
        c = coverage(eligible=sum(r["eligible"] for r in rows),answered=sum(r["answered"] for r in rows))
        return dict(starts=len(rows),points=sum(r["points"] for r in rows),no_playable_feed=sum(r["no_feed"] for r in rows),**c)
    rng = np.random.default_rng(4971204)
    # Resample whole starts within each original panel and retain the declared panel sizes.
    rep = np.zeros((20000,2),dtype=int)
    for name,*_ in PANELS:
        group = np.array([[r["eligible"],r["answered"]] for r in entries if r["panel"]==name])
        pick = rng.integers(len(group),size=(len(rep),len(group)))
        rep += group[pick].sum(axis=1)
    _write(root/"tt497_earned_rehearsal"/"opponent-audit.json",dict(
        overall=summarize(entries),bootstrap95=np.percentile(rep[:,1]/rep[:,0],[2.5,97.5]).tolist(),
        per_panel={n:summarize([r for r in entries if r["panel"]==n]) for n,*_ in PANELS},
        by_opening_profile={w:summarize([r for r in entries if r["width"]==w]) for w in ("compact","lateral")},
        landing_x_y_speed_p10_p50_p90=np.percentile(landings,[10,50,90],axis=0).tolist(),misses=misses,
        starts=entries,files=files,
        scope="Post-hoc recount of all six prospective test panels for the unchanged TT487 arm available "
              "at TT497. Each start counted once. Training, old-court controls and repeated source games excluded. "
              "Physical far strike AND subsequent legal landing required; opening feeds not denominator. "
              "Stratified bootstrap resamples starts; Wilson treats individual shots as independent. "
              "Separate from the preassigned 240-start absolute opponent qualification."))


if __name__=="__main__":
    audit()
