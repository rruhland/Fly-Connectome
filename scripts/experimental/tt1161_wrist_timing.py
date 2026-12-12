"""Read-only timing diagnosis of the TT1160 native substitutions."""
from pathlib import Path
import numpy as np

from . import tt1160_wrist_faults as W
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1161_wrist_timing')
REPORT = ROOT/'summary.json'


def window(x):
    return x is not None and x[4]<-.9 and -1.62<x[1]<-.49 and x[2]>.77


def errors(row,delta):
    data = row['measurements'][str(row['meta']['cue']+delta)]
    values = {}
    for name in ('wrist','fixed'):
        if data[name] is not None:
            err = np.subtract(data[name],data['grade'])
            values[name] = [float(1000*np.linalg.norm(err[:3])),float(np.linalg.norm(err[3:])),
                            float(1000*err[1]),float(err[4])]
    return values


def assess(i,row):
    meta = row['meta']
    game = _read(W.F.path(i))
    pt, = game['points']
    assert meta['rgb']==pt['rgb'] and meta['events']==digest_json(pt['events'])
    hit = max(e['step'] for e in pt['events'] if e['kind']=='contact' and e['side']==1)
    bounce = max(e['step'] for e in pt['events'] if e['kind']=='legal_return' and e['side']==-1)
    shifts = {}
    for name in ('wrist','fixed','grade'):
        crossing = next((t for t in range(meta['early'],meta['cue']+11)
                         if window(row['measurements'][str(t)][name])),None)
        shifts[name] = None if crossing is None else crossing-meta['cue']
    assert shifts['wrist']==0
    roles = {}
    for name,branch in row['arms'].items():
        legal,first_change,cues,late = [],{},{},[]
        for key,rec in branch.items():
            assert rec['same'] and rec['arrival']==meta['arrival']
            j,k = rec['start'],rec['switch']
            assert rec['tape'][:k-j]==pt['actions'][j:k]
            assert rec['first_change'] is None or rec['first_change']>=k
            if rec['hit'] is not None and rec['hit'] > rec['cue']+26:
                late.append(key)
            if rec['legal']:
                proof = rec['replay']
                assert proof['commands']==digest_json(rec['tape']) and proof['events']==rec['events']
                assert proof['legal'] and proof['ticks']==len(rec['tape'])
                legal.append(key)
            first_change[key] = (None if rec['first_change'] is None
                                 else rec['first_change']-meta['cue'])
            cues[key] = None if rec['cue'] is None else rec['cue']-meta['cue']
        roles[name] = dict(legal=legal,cue_shifts=cues,first_change=first_change,after_hold=late)
    return dict(i=i,id=pt['card']['id'],terminal=pt['terminal']['reason'],
                earlier=meta['early']-meta['cue'],bounce=bounce-meta['cue'],hit=hit-meta['cue'],
                crossing=shifts,roles=roles,errors={str(j):errors(row,j) for j in (0,5,10)})


def run():
    s = _read(W.ROOT/'summary.json')
    assert s['protocol']==_hash(W.PLAN)
    rows = []
    for i,h in enumerate(s['files']):
        assert _hash(W.path(i))==h
        rows.append(assess(i,_read(W.path(i))))
    errors_by_clock = {}
    for j in ('0','5','10'):
        errors_by_clock[j] = {}
        for role in ('wrist','fixed'):
            data = [r['errors'][j][role] for r in rows if role in r['errors'][j]]
            values = np.array(data)
            errors_by_clock[j][role] = dict(n=len(data),median=np.median(values,axis=0).tolist(),
                                            max_absolute=np.max(abs(values),axis=0).tolist())
    repaired = {}
    for role in W.ROLES:
        repaired[role] = {str(k):[r['i'] for r in rows if str(k) in r['roles'][role]['legal']]
                          for k in W.OFFSETS}
    exclude = [r['i'] for r in rows if any(v['after_hold'] for v in r['roles'].values())]
    sensitivity = {role:{k:[i for i in ids if i not in exclude] for k,ids in v.items()}
                   for role,v in repaired.items()}
    ROOT.mkdir(exist_ok=True)
    result = dict(script=_hash(Path(__file__)),source=_hash(W.ROOT/'summary.json'),
                  metric_columns=['position_mm','velocity_mps','longitudinal_mm','longitudinal_mps'],
                  errors=errors_by_clock,repaired=repaired,rows=rows,
                  contact_after_hold=exclude,excluding_late=sensitivity)
    _write(REPORT,result)
    print(repaired,errors_by_clock,flush=True)


if __name__=='__main__':
    run()
