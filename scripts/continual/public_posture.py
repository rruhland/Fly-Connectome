"""CL447. Condition on the public fact that no inward packet has arrived yet."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import branch_posture as teacher

ROOT = Path('artifacts/cl447_public_posture')
ROLES = ('dynamic','fixed','elapsed')


def track(obs,start,first):
    receipt = next(i for i in range(start,first+1) if obs[i][0])
    prior = next(np.array(x[:6]) for _,x,*_ in reversed(obs[:receipt+1]) if x is not None)
    values = []
    for t in range(receipt,first):
        x = obs[t][1]
        if x is not None:
            prior = np.array(x[:6])
        values.append(prior)
    return receipt,np.array(values)


def vote(current,history,labels,clock=False):
    if clock:
        return np.mean(labels,axis=0)>.5
    delta = (history-current)/np.maximum(history.std(axis=0),.01)
    cost = (delta*delta).mean(1)
    j = np.argsort(cost,kind='stable')[:8]
    return np.average(labels[j],axis=0,weights=1/(.1+cost[j]))>.5


def predict(bank,sequence):
    answers = {k:[] for k in ROLES}
    for t,measurement in enumerate(sequence):
        pool = [r for r in bank if len(r['trace'])>t]
        if pool:
            history = np.stack([np.r_[r['trace'][0],r['trace'][t]] for r in pool])
            labels = np.stack([r['bits'] for r in pool])
            for role in ('dynamic','elapsed'):
                value = vote(np.r_[sequence[0],measurement],history,labels,role=='elapsed')
                answers[role].append(value.tolist())
        else:
            for role in ('dynamic','elapsed'):
                answers[role].append(answers[role][-1])
        answers['fixed'].append(answers['dynamic'][0])
    return answers


def read(files,study,limits):
    records = {}
    for i,role in enumerate(('center','frozen')):
        for g in study.paths.load(files,study.old.audit.job.game.ROOT/role/f'live-{i}.json.gz')['games']:
            p, = g['points']
            records[role,p['card']['id']] = p
    for r in study.plan.examples(files,limits):
        key = tuple(r['key'])
        p = records[key[:2]]
        receipt,x = track(p['obs'],r['start'],r['first'])
        yield dict(key=key,bits=teacher.code(r['goals'][5]),trace=x,receipt=receipt,
                   low=r['rescue'])


def compare(data,r,start,choices,limits):
    first = r['first']
    receipt = data['receipt']
    at = round(r['fits']['free']['clock']+r['cue'])
    ref = r['reference'][start].copy()
    def simulate(bits):
        u = ref.copy()
        for t in range(start,at-5):
            target = r['target']
            if receipt<=t<first:
                target = teacher.posture(bits[t-receipt],'three',target)
            _,u = teacher.action(t,receipt,first,r['target'],target,r['reference'],at,u,limits)
        return u
    oracle = simulate([data['bits']]*(first-receipt))
    return {k:float(np.max(abs(simulate(bits)-oracle))) for k,bits in choices.items()}


def report():
    sys.setrecursionlimit(6000)
    from . import shared_preparation as study
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(teacher.__file__),Path(study.__file__),
             Path(study.plan.__file__),study.old.study.game.motor.BANK}
    limits = study.old.study.game.motor.Motor(False).limits[:,:5]
    all_rows = list(read(files,study,limits))
    selected = {(r['player'],r['launch'],r['leg']):(r,start) for r,_,start in study.cases(files)}
    assert len(all_rows)==76 and len(selected)==12
    rows = []
    for d in all_rows:
        key = d['key']
        bank = [o for o in all_rows if o['key'][1]!=key[1]]
        guesses = predict(bank,d['trace'])
        gap = compare(d,*selected[key],guesses,limits) if key in selected else None
        rows.append(dict(key=key,labels=d['bits'],roles=guesses,low=d['low'],gap=gap,receipt=d['receipt']))
    for role in ROLES:
        for label in (True,False):
            group = [r for r in rows if r['low']==label]
            scores = [sum(bool(r['roles'][role]) and r['roles'][role][t]==r['labels'] for r in group)
                      for t in (0,-1)]
            g = [v['gap'][role] for v in group if v['gap']]
            print(role,label,len(group),scores,sum(a<=.05 for a in g),np.round(g,2))
    study._write(ROOT/'results.json',dict(rows=rows,cpu=process_time()-begin,pins={
        str(f.resolve().relative_to(Path.cwd())):study.digest(f) for f in files}))


if __name__=='__main__':
    report()
