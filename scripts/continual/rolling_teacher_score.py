"""CL511. Check search traces and compare only matched earlier opportunities."""
from pathlib import Path
import sys
import numpy as np
from . import rolling_teacher as job
from .rolling_teacher import ROOT,worker,cuts,digest


def load(slot,files):
    f = ROOT/f'case-{slot}.json.gz'
    files.add(f)
    d = worker._read(f)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d


def check_steps(row):
    rng = np.random.default_rng([511,row['id']])
    center = np.zeros((4,5))
    scale = np.array([.20,.14,.09,.055])[:,None]
    solutions = row['solutions']
    for k,step in enumerate(row['steps']):
        noise = rng.standard_normal((job.BATCH,4,5))
        coeff = center+noise*scale*np.repeat([.25,.55,1.,1.7],job.BATCH//4)[:,None,None]
        found = [s for s in solutions if s[1]==k]
        assert len(found)==step['stable']<=step['legal']<=step['hit']<=job.BATCH
        for dist,_,i,c in found:
            np.testing.assert_array_equal(c,coeff[i])
            assert dist>0
        elite = coeff[step['elite']]
        center,scale = elite.mean(0),np.maximum(.01,elite.std(0)*.85)
    assert len(solutions)>=2 or len(row['steps'])==job.ROUNDS
    assert solutions==sorted(solutions) and bool(solutions)==bool(row.get('verified',{}).get('stable'))


def stats(rows):
    return dict(n=len(rows),hit=sum(r['control']['hit'] for r in rows),
        fixed=sum(r['steps'][0]['stable']>0 for r in rows),
        legal=sum(any(s['legal'] for s in r['steps']) for r in rows),
        stable=sum(bool(r['solutions']) for r in rows),
        several=sum(len(r['solutions'])>=2 for r in rows))


def main():
    sys.setrecursionlimit(6000)
    files = {Path(__file__),Path(job.__file__)}
    all_rows = []
    cpu = 0.
    for slot in range(4):
        d = load(slot,files)
        cpu += d['cpu']
        rows = iter(d['rows'])
        for lag in (0,cuts.LEAD):
            for s,p,t,j,r,h in cuts.cases(slot,files,lag):
                last = j==p['offers']-1
                if lag and (not last or not job.eligible(p,t,s)):
                    continue
                z = next(rows)
                assert (z['id'],z['leg'],z['lag'])==(p['card']['id'],j,lag)
                job.engine.check(p,j,z['control'])
                assert bool(z['control']['side'])!=last
                if last:
                    check_steps(z)
                all_rows.append(z)
        assert next(rows,None) is None
    ordinary = [r for r in all_rows if not r['lag'] and 'steps' in r]
    lead = [r for r in all_rows if r['lag']]
    assert len(ordinary)==24 and len(all_rows)-len(lead)==93
    earlier = {r['id']:r for r in lead}
    matched = [r for r in ordinary if r['id'] in earlier]
    def delta(positive):
        return [r['id'] for r in matched if bool(r['solutions'])!=positive and
                bool(earlier[r['id']]['solutions'])==positive]
    slots = {'cue':ordinary,'matched':matched,'earlier':lead,
             'hit':[r for r in ordinary if r['control']['hit']],
             'miss':[r for r in ordinary if not r['control']['hit']],
             'warning':[r for r in ordinary if r['flag']]}
    summary = {key:stats(rows) for key,rows in slots.items()}
    assert summary['warning']['n']==8
    passed = summary['cue']['stable']>=8 and summary['cue']['several']>=4 and summary['warning']['stable']>=2
    games = sorted(ordinary,key=lambda r:r['game'])
    medians = [float(np.median([r['leg']+extra*bool(r['solutions']) for r in games])) for extra in (0,1)]
    count = sum(1+2*bool(r['control']['side'])+3*bool(r.get('solutions'))+
        sum(job.BATCH+2*x['legal'] for x in r.get('steps',[])) for r in all_rows)
    out = dict(summary=summary,advance=passed,early_only=delta(True),cue_only=delta(False),
        early_eligible=len(delta(True))>=3,medians=medians,branches=count,cpu=cpu,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    print(summary,passed,delta(True),delta(False),medians,cpu,count)
    worker._write(ROOT/'results.json',out)


if __name__=='__main__':
    main()
