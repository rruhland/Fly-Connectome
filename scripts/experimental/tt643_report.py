"""Count all offers including cases with no control opportunity. Audit paired nominal rankings."""
from itertools import combinations
from pathlib import Path

from . import tt643_unassisted as T
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def records(p,role):
    for g in p["games"]:
        if g["role"]==role:
            f = T.path(g)
            z = _read(f)
            assert z["protocol"]==_hash(T.PLAN) and z["g"]==g
            yield f,z


def report():
    p = T.check()
    seen = set()
    metrics = {}
    changes,files = [],[]
    for role in ("practice","transfer"):
        rows = []
        total = cpu = replay = steps = 0
        for f,z in records(p,role):
            files.append(_hash(f))
            g = z["g"]
            src = _read(Path(g["path"]))
            total += len(z["rows"])
            steps += g["n"]
            cpu += z["cpu"]
            replay += z["replay"]
            for r in z["rows"]:
                c = r["case"]
                pt = src["points"][c["point"]]
                outcome = T.A.receipts.pair_result(pt,c["leg"])
                assert c["arrival"]==outcome["incoming"] and c["paid"]==outcome["legal"]
                if not r["eligible"]:
                    continue
                rows.append(r)
                t = r["onset"]+T.DELAY
                assert digest_json(pt["actions"][:t])==r["prefix"] and r["actions"]==pt["actions"][t:t+21]
                if r["pair"] is None:
                    continue
                assert role=="practice" and r["pair"] not in seen
                seen.add(r["pair"])
                pair = _read(T.comparison.ROOT/f'trial-{r["pair"]:02}.json.gz')
                assert pair["i"]==r["pair"] and pair["protocol"]==_hash(T.comparison.PLAN)
                real = [int(pair["results"]["stock"][name]["legal"]) for name in T.comparison.FINISH]
                loss = r["grade"]["loss"][1:]
                assert real[0]==int(c["paid"])
                for a,b in combinations(range(3),2):
                    if real[a]!=real[b]:
                        changes.append(dict(pair=r["pair"],a=a,b=b,ordered=(real[a]-real[b])*(loss[b]-loss[a])>0))
        stats = {}
        for flag,key in ((True,"paid"),(False,"fault")):
            sample = [r for r in rows if r["case"]["paid"]==flag]
            stats[key] = [sum(r["grade"]["ok"][0]==flag for r in sample),len(sample)]
        metrics[role] = dict(stats,total=total,observed=len(rows),cpu=cpu,replay=replay,steps=steps,
                             balanced=sum(v[0]/v[1] for v in stats.values())/2)
    right = sum(v["ordered"] for v in changes)
    assert len(seen)==59 and sum(v["total"] for v in metrics.values())==326
    advance = (sum(v["observed"] for v in metrics.values())>=.95*326 and right>=.8*len(changes)
               and all(v["balanced"]>=.85 for v in metrics.values()))
    print(metrics,right,len(changes),advance)
    _write(T.ROOT/"summary.json",dict(protocol=_hash(T.PLAN),audit=_hash(Path(__file__)),files=files,
          metrics=metrics,changes=changes,right=right,advance=advance))


if __name__=="__main__":
    report()
