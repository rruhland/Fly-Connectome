"""CL1634. Reconstruct matched outcomes and motion from archived native trials."""
from pathlib import Path
import json

import numpy as np

from . import late_meeting as model, late_meeting_native as trial
from .late_meeting_capture import ROOT, SOURCE, cpu, history, pins


def verdict(data, index):
    hit = np.array(data['hits'])[:,index]
    win = np.array(data['wins'])[:,index]
    assert not (win&~hit).any()
    return dict(index=int(index),hit=bool(hit[0]),legal=bool(win[0]),
                stable=bool(win.all()),wins=win.tolist())


def opportunity(row, indices):
    def first(mask):
        ids = np.flatnonzero(mask)
        return min(ids.tolist(),key=lambda i:row['scores'][i-1]) if len(ids) else None
    legal = np.asarray(row['wins'])
    hit = np.asarray(row['hits'])
    return dict(touches=int((hit[0]&indices).sum()),wins=int((legal[0]&indices).sum()),
                stable=int((legal.all(0)&indices).sum()),first_win=first(legal[0]&indices),
                first_stable=first(legal.all(0)&indices))


def motion(row, index, prev):
    n = min(row['steps'][0],row['steps'][index])
    def compute(i):
        u = np.vstack((prev[0],row['rates'][i][:n]))
        q = np.vstack((prev[1],row['q'][i][:n]))
        return history.motion(u,q)
    return dict(interval=n,index=index,before=compute(0),after=compute(index))


def describe(row, original, sibling):
    assert original['card']['id']==row['id'] and row['offset']==original['shift']
    t = row['tick']-1
    prev = (original['actions'][t][:5],original['obs'][t][2])
    usual = np.r_[False,model.SETTINGS[:,0]<0]
    reverse = np.r_[False,model.SETTINGS[:,0]>0]
    available = opportunity(row,usual|reverse)
    baseline = verdict(row,0)
    k = available['first_stable'] or available['first_win']
    stats = dict(id=row['id'],offset=row['offset'],panel=row['panel'],
                 public_gap_mm=1000*row['radius'],original=baseline,
                 selected=verdict(row,row['selected']),ungated=verdict(row,row['best']),
                 available=available,usual=opportunity(row,usual),reverse=opportunity(row,reverse),
                 eligible=bool(row['selected']),model_motion=motion(row,row['best'],prev),
                 checked_ticks=row['checked_ticks'],model_cpu=row['fit_cpu'])
    if k and not baseline['legal']:
        stats['diagnosis'] = dict(choice=verdict(row,k),movement=motion(row,k,prev),
            sibling=verdict(sibling,k) if sibling is not None else None,
            predicted_gap_mm=1000*row['predicted_radius'][k-1],
            settings=model.SETTINGS[k-1].tolist(),
            shift_ticks=row['codes'][k-1][10],prior_ticks=row['prior_code'][10])
    direct = row.get('transfer')
    if direct:
        assert direct['source']!=row['id']
        stats['donor'] = direct['source']
        stats['direct_motion'] = motion(direct,1,prev)
    for j,key in enumerate(('direct','negated'),1):
        stats[key] = verdict(direct,j) if direct else baseline
    return stats


def summary(rows, key):
    old = [r['original'] for r in rows]
    new = [r[key] for r in rows]
    scores = dict(hit=sum(a['hit'] for a in new),by_height=np.sum(
        [a['wins'] for a in new],axis=0).tolist())
    for field in ('legal','stable'):
        scores[field] = sum(r[field] for r in new)
        for label,flag in (('saves',True),('losses',False)):
            scores[field+'_'+label] = [[r['id'],r['offset']] for r,a,b in zip(rows,old,new)
                                         if b[field]==flag and a[field]!=flag]
    return scores


def summarize(rows, archive):
    details = [describe(row,archive[i],rows[i^1] if i^1<len(rows) else None)
               for i,row in enumerate(rows)]
    protected = [r for r in details if r['original']['legal']]
    assert all(r['offset']==6 for r in protected)
    misses = [r for r in details if not r['original']['hit']]
    assert all(r['offset']==0 for r in misses)
    roles = ['original','selected','ungated']
    if all('transfer' in row for row in rows) and any(row['transfer'] for row in rows):
        roles.extend(('direct','negated'))
    stats = {k:summary(details,k) for k in roles}
    return dict(n=len(details),eligible=sum(r['eligible'] for r in details),
                protected=len(protected),misses=len(misses),scores=stats,
                diagnostic={k:[r['id'] for r in misses if r['available'][k]]
                            for k in ('touches','wins','stable')},details=details)


def main():
    path = ROOT/'trials.json.gz'
    data = history.load(path)
    np.testing.assert_array_equal(data['settings'],model.SETTINGS)
    report = summarize(data['rows'],history.load(SOURCE)['rows'])
    report.update(native_cpu=data['cpu'],score_cpu=cpu(),
                  pins=pins({path,Path(__file__),Path(trial.__file__),SOURCE}))
    with (ROOT/'results.json').open('x') as output:
        json.dump(report,output,indent=2,allow_nan=False)
        output.write('\n')
    print(report['scores'],report['diagnostic'],cpu())


if __name__=='__main__':
    main()
