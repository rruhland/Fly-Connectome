"""CL035. Carry tracking memory across archives, then check for interference."""
from pathlib import Path
import json
import numpy as np

from . import posture_memory as memory
from .posture_trials import ROOT,DATA,t,read,digest


def play(agent,d,early=False,update=True):
    choices = []
    for i in np.unique(d['index']):
        ix = np.flatnonzero(d['index']==i)
        j = ix[agent.choose(d['initial'][ix],d['target'][ix],d['rate'][ix])]
        choices.append(int(j))
        if update:
            agent.update(d['initial'][j],d['target'][j],d['rate'][j],d['error'][j],bool(d['win'][j]),early)
    return choices


def transfer(role,prior,later):
    agent = memory.Tracker(role)
    first = play(agent,prior,True)
    before = play(agent,prior,update=False)
    if role=='reset':
        agent = memory.Tracker(role)
    second = play(agent,later)
    after = play(agent,prior,update=False)
    return dict(first=first,before=before,second=second,after=after)


def compare(y,ref,ids):
    return dict(wins=int(y.sum()),gained=ids[y&~ref].tolist(),lost=ids[~y&ref].tolist())


def selected(d,choices,n):
    played = np.zeros((n,2),bool)
    err = np.full(n,np.nan)
    ix = d['index'][choices]
    np.testing.assert_array_equal(ix,np.unique(d['index']))
    played[ix,0] = d['win'][choices]
    played[ix,1] = d['stress'][choices].all(1)
    err[ix] = np.linalg.norm(d['error'][choices],axis=1)
    return played,err


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(f)==h for f,h in meta['pins'].items())
    rows = read(t.u.phase.base.ROOT/'cases.json')['rows']
    with np.load(memory.DATA) as f,np.load(DATA) as g,np.load(t.u.phase.DATA) as ref:
        prior,later = dict(f),dict(g)
        original = np.column_stack((ref['win'][:,1,0],ref['stress'][:,1,0].all(1)))
    ids = np.flatnonzero([not r['low'] for r in rows])
    first,second = ids[ids<61],ids[ids>=61]
    assert len(first)==27 and len(second)==83
    absent = [r[0] for r in meta['absent']]
    np.testing.assert_array_equal(np.sort(np.r_[np.unique(later['index']),absent]),second)
    assert not set(rows[i]['launch'] for i in first)&set(rows[i]['launch'] for i in second)
    assert not (later['stress']&~later['win'][:,None]).any()
    choices = {role:transfer(role,prior,later) for role in memory.ROLES}
    measured = {role:selected(later,c['second'],len(rows)) for role,c in choices.items()}
    common = np.isfinite(np.stack([v[1] for v in measured.values()])).all(0)
    summary = {}
    for role,c in choices.items():
        played,error = measured[role]
        before,after = [selected(prior,c[k],len(rows))[0][first] for k in ('before','after')]
        retention = dict(before=before.sum(0).tolist(),after=after.sum(0).tolist(),
                         paired=compare(after[:,1],before[:,1],first),
                         legal=compare(after[:,0],before[:,0],first))
        data = dict(retention=retention)
        for name,block in [('start',second[:10]),('all',second)]:
            ok = block[common[block]]
            data[name] = dict(legal=compare(played[block,0],original[block,0],block),
                              paired=compare(played[block,1],original[block,1],block),
                              error=float(np.median(error[ok])) if len(ok) else None,common=int(len(ok)))
        summary[role] = data
    def won(role,block='all'):
        return summary[role][block]['paired']['wins']
    carry = summary['carry']
    count = won('carry')
    passed = (count>=won('reset')+2 and won('carry','start')>=won('reset','start')
              and min(count-won(r) for r in ('wins','faults','frozen'))>0
              and count>=max(won(r) for r in ('geometry','simple'))+2
              and carry['retention']['after'][1]>=carry['retention']['before'][1])
    eligible = [r for r in ('carry','faults') if len(summary[r]['all']['paired']['gained'])>=5
                and won(r)>=original[second,1].sum()]
    union = [len(set(later['index'][v])) for v in (later['win'],later['stress'].all(1))]
    return dict(summary=summary,choices=choices,paired_transfer=passed,distill=eligible,
                launches=len(set(rows[i]['launch'] for i in second)),cpu=meta['cpu'],absent=absent,
                trials=int(len(later['win'])+2*later['win'].sum()),upper_bound=union,
                original=original[second].sum(0).tolist(),script=digest(Path(__file__)),
                learner=digest(memory.__file__))


if __name__=='__main__':
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in out.items() if k not in ('summary','choices')})
    for role,r in out['summary'].items():
        ret = r['retention']
        print(role,[(r[k]['legal']['wins'],r[k]['paired']['wins'],r[k]['error'],r[k]['common'])
                    for k in ('start','all')],ret['before'],ret['after'])
