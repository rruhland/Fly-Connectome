"""CL1316. Compare responses with and without an actual movement."""
from copy import deepcopy
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time,perf_counter
from zipfile import ZipFile
import numpy as np

from .servo_profile import PRIOR
from . import effect_bank as model,effect_probe as env,body_choice as prev,opening_replay

ROOT = Path('artifacts/cl1316_action_effect')
Z = ROOT.parent/'cl1315_body_choice/body-choice.zip'


def predict(choice,q,branch):
    # Score only completed intervals. No synthetic outcome is ever learned.
    copy = deepcopy(choice)
    pos = q.copy()
    pos += copy.tick(branch[0],pos)
    weights = copy.weight()
    for u in branch[1:]:
        pos += weights@np.array([p.body.tick(u,pos,False)['adaptive'] for p in copy.models])
    return pos-q


def matched(learner,q,branch):
    copy = deepcopy(learner)
    pos = q.copy()
    for i,u in enumerate(branch):
        pos += copy.tick(u,pos,i==0)
    return pos-q


def score(errors):
    return dict(axes=float(abs(errors).mean()),z=float(abs(errors@opening_replay.LEVER).mean()))


def run(records,profile):
    bank = model.Bank(json.loads(PRIOR.read_text())['broad'])
    choice = prev.Choice([profile])
    desk = prev.Profile(profile).body.linear
    rows,times,projections = [],[],[]
    for key,(u,q,probes) in records:
        bank.start()
        choice.reset()
        desk.reset()
        for i,(a,b) in enumerate(zip(u,q,strict=True)):
            tick = perf_counter()
            bank.read(b)
            estimates = bank.filters()
            linear = perf_counter()-tick
            if i in probes:
                branches,targets,controller = probes[i]
                if controller is not None:
                    estimates['player'] = controller
                out = {k:np.array([bank.travel(w,branch) for branch in branches]) for k,w in estimates.items()}
                start = perf_counter()
                out['recursive'] = np.array([predict(choice,b,branch) for branch in branches])
                projections.append((perf_counter()-start)/len(branches))
                out['desk_linear'] = np.array([matched(desk,b,branch) for branch in branches])
                metrics = {}
                for k,y in out.items():
                    e = y-targets
                    measures = dict(travel=score(e))
                    if len(e)==2:
                        measures.update(effect=score(e[0]-e[1]))
                    metrics[k] = measures
                rows.append(dict(key=key,at=i,gap=float(abs(bank.sent-b).mean()),
                                 change=float(abs(bank.sent-a).mean()),metrics=metrics))
            desk.tick(a,b)
            bank.issue(a)
            start = perf_counter()
            choice.tick(a,b)
            times.append((linear,perf_counter()-start))
        bank.end()
    return rows,np.percentile(times,[50,95],axis=0).tolist(),np.percentile(projections,[50,95]).tolist()


def summary(rows):
    return {k:{f:{j:float(np.mean([r['metrics'][k][f][j] for r in rows])) for j in ('axes','z')}
               for f in scores} for k,scores in rows[0]['metrics'].items()}


def main():
    from .hold_forecast import read
    start = process_time()
    with ZipFile(Z) as z:
        profile = json.loads(z.read('body-choice/desk-early.json'))
        real = []
        for key,tape in read(StringIO(z.read('body-choice/later.csv').decode())):
            u,q = (np.array(x) for x in list(zip(*tape))[1:])
            probes = {i:(u[None,i:i+4],q[None,i+4]-q[i],None) for i in (0,5) if i+4<len(q)}
            real.append((key,(u,q,probes)))
    sim = []
    plant = env.Probe()
    parent = ROOT.parent/'cl1296_sliding_switch'
    for g in range(4):
        with gzip.open(parent/f'part-{g}.json.gz') as f:
            for r in json.load(f)[:8]:
                assert r['role']=='online'
                sample = plant.trials(g,r)
                if sample:
                    sim.append((r['seed'],sample))
    study = {}
    for key,records in [('sim',sim),('desk',real)]:
        rows,times,projections = run(records,profile)
        groups = dict(all=rows,opening=[r for r in rows if r['at']==0],later=[r for r in rows if r['at']])
        if key=='sim':
            groups['return'] = [r for r in rows if r['key']>=129619]
            groups['late_return'] = [r for r in groups['return'] if r['at']]
        stats = {k:summary(v) for k,v in groups.items()}
        study[key] = dict(rows=rows,times=times,stats=stats,projections=projections)
        print(key,times)
        for g,s in stats.items():
            print(g,len(groups[g]),'travel joint and lift, effect joint and lift')
            for k,v in s.items():
                print(k,*(round(d,5) for w in v.values() for d in w.values()))
    sources = [parent/'results.json',Z.parent/'results.json']
    files = {Path(__file__),Path(model.__file__),Path(env.__file__),Path(opening_replay.__file__),
             env.fast_impact.FIT,Path(env.fast_impact.__file__),ROOT/'PROTOCOL.md',*sources,
             *(Path(p) for src in sources for p in json.loads(src.read_text())['pins'])}
    study.update(cpu=process_time()-start,pins={str(p.resolve().relative_to(Path.cwd())):
                 sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(study,allow_nan=False)+'\n')
    print(study['cpu'])


if __name__=='__main__':
    main()
