"""CL720. Compare earlier access and continuing learning on identical prefixes."""
from hashlib import sha256
import json
import numpy as np
from . import exposure_score as base, rising_pair as study

ROOT, ROLES = study.ROOT, study.ROLES


def change(a, b):
    delta = dict(write=None, motion=None)
    for x,y in zip(a['trace'],b['trace'],strict=True):
        if delta['write'] is None:
            assert x['obs']==y['obs'] and x['measured']==y['measured']
            if x['issued']!=y['issued']:
                delta['write'] = x['i']/30
        if delta['motion'] is None and x['measured']!=y['measured']:
            assert delta['write'] is not None and x['i']/30>delta['write']
            delta['motion'] = x['i']/30
    if delta['write'] is None:
        assert a['contacts']==b['contacts']
    if len(a['contacts'])>=3:
        contact = a['contacts'][2]['time']
        for k,t in list(delta.items()):
            delta[k+'_lead_ms'] = None if t is None else 1000*(contact-t)
    return delta


def run():
    paths = [ROOT/f'case-{i}.json.gz' for i in range(6)]
    trials = []
    with study.play.engine('rising_pair') as step:
        for i,p in enumerate(paths):
            group = study.play.read(p)
            assert [(r['flex'],r['role']) for r in group]==[(f,k) for f in (False,True) for k in ROLES]
            for row in group:
                assert row['seed']==72001+i and row['mode']==('moved' if i%2 else 'fast')
                base.check(row,step)
                r = base.evaluate(row)
                r['difference'] = change(group[len(ROLES) if r['flex'] else 0],row)
                labels = [t['effect']['label'] for t in row['trace'] if t['effect']['label']]
                for event in labels:
                    assert (event['index']+1)/30<=event['now']+1.e-9
                if r['role'] in ('first','table'):
                    assert len(set(t['effect']['slope'] for t in row['trace'] if t['effect']['n']))<=1
                r['label_times'] = [a['now']-.5 for a in labels]
                r['leads_ms'] = [1000*(r['contacts'][j+1][-1]-t) for j,t in
                                 enumerate(r['label_times']) if j+1<len(r['contacts'])]
                trials.append(r)
    return trials, {str(p):sha256(p.read_bytes()).hexdigest() for p in paths}


def analyze(trials):
    groups = {k:[r for r in trials if r['role']==k] for k in ROLES}
    scores = {k:base.summarize(g) for k,g in groups.items()}
    for k,g in groups.items():
        s = scores[k]
        s['lead_ms'] = [[r['leads_ms'][j] if len(r['leads_ms'])>j else None for r in g] for j in (0,1)]
        s['changed'] = sum(r['difference']['write'] is not None for r in g)
        s['changed_before_third'] = sum((r['difference'].get('motion_lead_ms') or 0.)>0 for r in g)
        s['radius'] = float(np.mean([r['contacts'][j][2] if len(r['contacts'])>j else 76.
                                     for j in (1,2,3) for r in g]))
        print(k,s['active'],s['pair'],s['all_active'],s['changed'],s['changed_before_third'],
              [round(float(np.median([v for v in series if v is not None])),1)
               if any(v is not None for v in series) else None for series in s['lead_ms']])
    effects = {}
    def pairs(role):
        return np.array([r['active'][1:3]==[True,True] for r in groups[role]],int)
    for k in ROLES[1:]:
        gain = pairs('two') - pairs(k)
        body = gain.reshape(-1,2).sum(axis=0)
        trimmed = int(gain.sum()-gain.reshape(-1,2).sum(axis=1).max())
        passed = (gain.sum()>=3 and trimmed>0 and min(body)>0
                  and scores['two']['active'][1]>=scores[k]['active'][1]-1 and not scores['two']['early'])
        effects[k] = dict(delta=int(gain.sum()),wins=int(sum(gain>0)),losses=int(sum(gain<0)),
                          body=body.tolist(),without_best=trimmed,passed=bool(passed))
    return dict(scores=scores,effects=effects,early=effects['three']['passed'],
                learning=effects['table']['passed'] and effects['first']['passed'],trials=trials)


def main():
    records, digests = run()
    result = dict(**analyze(records),digests=digests)
    print(result['effects'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    main()
