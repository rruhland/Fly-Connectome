"""CL1968. Responsive histories with disjoint memory and same-offer reissues."""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import rebound_error as m, rebound_error_active as active
from . import rebound_error_train as train, rebound_error_transfer as replay
from . import rebound_error_panels as panel, field_context as previous


ROOT = train.ROOT
FIXED = ("reset","quick","desk","fixed")
PRIMARY = ("carry","body","optics","zero","first","last","wrong","shuffled",
           "reset","quick","desk","fixed","body_fit","context","flip_height","flip_lag")
SECONDARY = active.Memory.EXTRA
GATES = dict(pilot="paired",steady="paired",change="paired",prior="strict",images="cross")


@lru_cache(maxsize=None)
def archive(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def init(mode):
    if mode=="context":
        return previous.Memory(archive(panel.earlier.BANK),"last")
    if mode in SECONDARY:
        key = "constant" if mode=="constant" else "carry"
        result = archive(ROOT/f"active-{key}-196807.npz")
        return active.Memory(result["prior"],result["weights"],result["gain"],mode)
    key = dict(fixed="fixed",body_fit="body").get(mode,"carry")
    result = archive(ROOT/f"{key}-196805.npz")
    original = train.score.MOTORS
    if mode in original:
        return m.Memory(archive(original[mode])["weights"],result["weights"],"reset")
    return m.Memory(result["prior"],result["weights"],
                    dict(shuffled="carry",body_fit="body").get(mode,mode))


def prior(learner):
    if isinstance(learner,previous.Memory):
        key = previous.MOTORS[learner.choose()]
        return archive(train.score.MOTORS[key])["weights"],learner.checkpoint()
    return learner.weights(),learner.save()


def advance(learner,result):
    if isinstance(learner,previous.Memory):
        info = result["older"]
        learner.learn(learner.choose(),None if info is None else previous.Evidence(**info))
        state = json.loads(json.dumps(learner.checkpoint()))
        fresh = init("context")
        fresh.restore(state)
        assert learner.choose()==fresh.choose() and fresh.checkpoint()==state
        return fresh
    return replay.update(learner,result)


def donors(batch):
    """Rotate usable feedback at the same completed stage, with no future data."""
    eligible = [i for i,x in enumerate(batch) if x["shuffled"]["evidence"] is not None]
    return dict(zip(eligible,np.roll(eligible,1).tolist())) if len(eligible)>1 else {}


def run(roster,gate,modes):
    t0 = process_time()
    live = [{key:init(key) for key in modes} for _ in roster]
    record = {key:[[] for _ in roster] for key in modes}
    performed = 0
    for j in range(len(roster[0].p)):
        batch = []
        for i,world in enumerate(roster):
            actions,results = {},{}
            for mode in modes:
                w,state = prior(live[i][mode])
                raw = w.tobytes()
                if raw not in actions:
                    row = replay.trial(w,world.p[j],world.seeds[j],world.scenes[j],
                                       gate=gate,changed=world.shifted[j],normalized=True)
                    replay.verify(row)
                    actions[raw] = row
                    performed += 1
                results[mode] = dict(actions[raw],before=state,weights=w.tolist())
            batch.append(results)
        foreign = donors(batch) if "shuffled" in modes else {}
        for i,results in enumerate(batch):
            for mode,row in results.items():
                other = foreign.get(i,i) if mode=="shuffled" else i
                new = advance(live[i][mode],batch[other][mode])
                row.update(after=prior(new)[1],source=other)
                live[i][mode] = new
                record[mode][i].append(row)
        print(j,"trials",performed,"powers",*[sum(x[j]["power"] for x in record[k]) for k in modes],
              "cpu",round(process_time()-t0,2),flush=True)
    return record,performed


def stats(rows):
    d = replay.s.score(rows)
    d.update(visible=sum(x["evidence"] is not None for x in rows),
             next=sum(x["next"] is not None for x in rows),
             total50=sum(x["strict"] for x in rows),
             late=sum(x["late"] for x in rows),
             endings=dict(Counter(x["reason"] for x in rows)))
    early = [x for x in rows if "early_issued" in x]
    d["early"] = len(early)
    if early:
        d.update({k:np.mean([x[k] for x in early],axis=0).tolist()
                  for k in ("early_issued","early_measured")})
    return d


def summarize(games,worlds):
    n = len(games[0])
    flat = [x for row in games for x in row]
    settings = [w.group for w in worlds]
    split = {key:stats([x for i,row in enumerate(games) if settings[i]==key for x in row])
             for key in sorted(set(settings))}
    return dict(all=stats(flat),group=split,by_drop=[stats([row[j] for row in games]) for j in range(n)],
                totals=[sum(x["power"] for x in row) for row in games])


def meta(world):
    return dict(label=world.label,group=world.group,scenes=world.scenes,seeds=world.seeds,
                shifted=world.shifted,params=world.p.tolist())


def pins():
    paths = [panel.earlier.BANK,panel.earlier.ROOT/"results.json.gz",train.d.OLD,train.d.CURVES,
             *train.score.MOTORS.values(),ROOT/"PROTOCOL.md",ROOT/"COMPARE.md"]
    here = Path(__file__).parent
    paths.extend(here/f"{name}.py" for name in
                 ("desk_cameras","field_court","field_cameras","field_vision","field_receipts",
                  "field_drops","field_rates","field_rates_score","field_rates_train","field_session",
                  "field_session_score","release_optics","release_optics_images","field_context",
                  "field_context_score","field_context_train"))
    paths.extend(here/f for f in ("field_court.cpp","sliding_impact.inc","fast_impact.cpp"))
    paths.extend(here.glob("rebound_error*.py"))
    paths.extend(ROOT.glob("*-196805.npz"))
    paths.extend(ROOT.glob("*-196807.npz"))
    return {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest()
            for f in sorted(paths) if f.exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=list(GATES))
    parser.add_argument("--modes",nargs="+",default=PRIMARY+SECONDARY)
    parser.add_argument("--save")
    args = parser.parse_args()
    if args.name=="images":
        import cv2
        cv2.setNumThreads(1)
    t0 = process_time()
    path = ROOT/f"{args.save or args.name}.json.gz"
    if path.exists():
        raise FileExistsError(path)
    if args.name!="pilot" and not (ROOT/"COMPARE.md").is_file():
        raise RuntimeError("Lock the design before transfer")
    roster = panel.roster(args.name)
    print(args.name,*args.modes,flush=True)
    games,trials = run(roster,GATES[args.name],args.modes)
    metrics = {key:summarize(g,roster) for key,g in games.items()}
    for key,row in metrics.items():
        a = row["all"]
        print(key,a["armed"],a["powers"],a["total50"],a["runs"],a["strict"],
              np.array(a["measured"]).round(2).tolist(),round(a["coast"],1),flush=True)
    result = dict(name=args.name,gate=GATES[args.name],worlds=list(map(meta,roster)),
                  games=games,summary=metrics,trials=trials,pins=pins(),cpu=process_time()-t0)
    with path.open("xb") as out:
        out.write(gzip.compress(json.dumps(result,allow_nan=False,separators=(",",":")).encode(),
                                compresslevel=5,mtime=0))


if __name__=="__main__":
    main()
