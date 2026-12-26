"""CL1248. Compare body retrieval with learning one response on the same motions."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import body_recall,prefix_response_score as prior
from .prefix_response_score import arm,match,opening,LEVER

ROOT = Path('artifacts/cl1248_body_recall')
ROLES = ('both','fits','association','reset','single','lock','all')


def trial(bank,covariance,mode,records):
    m = body_recall.Recall(bank,covariance,mode)
    rows = []
    for key,u,q,expected in records:
        w,p = m.predict(u[:6],q[:6])
        choice = list(m.bank)[int(np.argmax(p))]
        prediction = np.vstack((np.zeros(3),opening.trajectory(u[:-1],w)))
        residual = (prediction-q)[5:]
        delta = residual[3:]-residual[:-3]
        rows.append(dict(id=key,mae=float(abs(delta).mean()),lift=float(abs(delta@LEVER).mean()),
                         choice=choice,correct=choice==expected,p=p.tolist()))
        m.commit(u,q)
    return rows


def summary(trials,condition):
    selected = [v for key,v in trials.items() if (key=='desk')==condition]
    summary = {}
    for role in ROLES:
        rows = [t[role] for t in selected]
        scores = {}
        for label,indices in dict(first=[0],later=list(range(1,8)),switch=[3],changed=[4,5],restore=[6],
                                  after=[7],all=list(range(8))).items():
            items = [r[i] for r in rows for i in indices]
            scores[label] = dict(mae=float(np.mean([r['mae'] for r in items])),
                                 lift=float(np.mean([r['lift'] for r in items])),
                                 n=len(items),correct=sum(r['correct'] for r in items))
        gains = [np.mean([r['mae']-b['mae'] for r,b in zip(t[role][1:],t['both'][1:],strict=True)])
                 for t in selected]
        if len(selected)>1:
            scores['outside'] = float(np.mean(sorted(gains)[:-1]))
        summary[role] = scores
    return summary


def main():
    start = process_time()
    raw = arm.logs.recorded()
    records = list(arm.logs.read(StringIO(raw)))
    table = json.loads(arm.PRIOR.read_text())['broad']
    fit = arm.Profile()
    for key,tape in records[:10]:
        fit.follow(tape)
    bank = match.choices(table['mean'],fit.model.w)
    examples = [(k,np.array([u for _,u,q in t]),np.array([q for _,u,q in t])) for k,t in records[10:]]
    sources = dict(desk=[(*row,'mean') for row in examples])
    sims = [list(prior.simulated(examples,alt)) for alt in (False,True)]
    for initial in (0,1):
        for sign in ('quiet','plus','minus'):
            history = []
            for i in range(8):
                alt = initial ^ int(3<=i<=5)
                key,u,q = sims[alt][i]
                history.append((key,u,q[sign],'102' if alt else 'mean'))
            sources[f'{initial}_{sign}'] = history
    trials = {k:{role:trial(bank,table['P'],role,v) for role in ROLES} for k,v in sources.items()}
    parent = prior.ROOT/'results.json'
    previous = json.loads(parent.read_text())
    for a,b in zip(trials['desk']['reset'],previous['result']['5']['desk']['rows'].values(),strict=True):
        assert abs(a['mae']-b['loss']['soft']['mae'])<1.e-12
    files = {Path(__file__),Path(body_recall.__file__),ROOT/'PROTOCOL.md',parent,*map(Path,previous['pins'])}
    output = dict(trials=trials,desk=summary(trials,True),sim=summary(trials,False),cpu=process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(output,allow_nan=False)+'\n')
    for k in ('desk','sim'):
        for role,v in output[k].items():
            print(k,role,*[round(v[j]['mae'],4) for j in ('first','later','switch','changed','restore','after')],
                  v['all']['correct'],v.get('outside'))
    print(output['cpu'])


if __name__=='__main__':
    main()
