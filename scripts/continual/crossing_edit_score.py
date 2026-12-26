"""CL1552 and CL1556. Score all assigned opportunities, including abstentions."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import crossing_edit as edit, crossing_transfer as transfer
from . import local_drive_play_score as scores, signed_response_archive as archive

ROLES = ('unchanged','toward','opposite')


def motion(row):
    """Compare on the shared part only. Sum over all joints and intervals."""
    n = min(row['steps'])
    u = np.array(row['rates'])[:,:n-1]
    q = np.array(row['q'])[:,:n]
    v = np.diff(q,axis=1)*60
    def variation(x):
        return abs(np.diff(x,axis=1)).sum(axis=(1,2)).tolist()
    return dict(intervals=n-1,command=variation(u),velocity=variation(v),
                travel=abs(np.diff(q,axis=1)).sum(axis=(1,2)).tolist(),
                residual=np.linalg.norm(row['ref_drift'],axis=1).tolist())


def summarize(rows):
    nominal = [r['trials'][0] for r in rows]
    legal = np.array([[t['legal'] for t in r['trials']] for r in rows])
    awards = {name:scores.awards(legal,[i]*len(rows)) for i,name in enumerate(ROLES)}
    active = [r for r in rows if r['trials'][0]['predicted'] is not None]
    movement = [motion(r['trials'][0]) for r in active]
    total = {key:np.sum([m[key] for m in movement],axis=0).tolist()
             for key in ('command','velocity','travel')} if movement else {}
    fired = []
    for r,m in zip(active,movement,strict=True):
        t = r['trials'][0]
        if t['delivered'] is None:
            fired.append(dict(id=r['id'],leg=r['leg'],game=r['game'],
                              legal=[u['legal'] for u in r['trials']],hits=t['hit'],motion=m,
                              common_mm=None,direction_deg=None,speed=None,crossing=None))
            continue
        d = np.array(t['delivered']['change'])
        angle = np.degrees(2*np.arcsin(np.linalg.norm(d[:,3:6],axis=1)*.5))
        fired.append(dict(id=r['id'],leg=r['leg'],game=r['game'],
            legal=[u['legal'] for u in r['trials']],hits=t['hit'],motion=m,
            common_mm=(d[:,:3]*1000).tolist(),direction_deg=angle.tolist(),
            speed=d[:,6].tolist(),crossing=[x['mm'] if x else None for x in t['delivered']['crossing']]))
    return dict(total=len(rows),awards=awards,abstentions=sum(t['cut'] is None for t in nominal),
                contacts=np.sum([t['hit'] for t in nominal],axis=0).tolist(),
                fired=fired,edited=len(active),variation=total,
                prior_wins=sum(r['trials'][0]['legal'][0] for r in active),
                reissues=sum(len(t['steps']) for r in rows for t in r['trials']))


def run(root):
    start = process_time()
    path = root/'trials.json.gz'
    data = archive.read(path)
    assert all(archive.digest(k)==h for k,h in data['pins'].items())
    rows = data['rows']
    proof = {}
    if root == transfer.ROOT:
        groups = dict(later=[r for r in rows if r['slot']<2],
                      opening=[r for r in rows if r['slot']>=2 and not r['leg']],
                      follow=[r for r in rows if r['slot']>=2 and r['leg']])
        assert list(map(len,groups.values()))==[74,24,42]
        all_cases = rows+data['pilot']
        active = [r for r in all_cases if r['active']]
        proof = dict(plans=len(all_cases),first_plan=min(r['decision'] for r in all_cases),
                     minimum_changed=min(r['first'] for r in active if 'first' in r),
                     active=len(active),revision=sum(r['changed'] for r in all_cases),
                     interrupted=sum(r['recovery'] is not None and
                         r['recovery']<r['decision']+9 for r in active))
    else:
        groups = dict(second=rows)
    report = {k:summarize(v) for k,v in groups.items()}
    for name,d in report.items():
        print(name,d['total'],d['edited'],d['awards']['toward'],d['variation'])
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p)
            for p in (path,Path(__file__),Path(scores.__file__),Path(archive.__file__))}
    result = dict(report=report,proof=proof,pins=pins,native_cpu=data['cpu'],score_cpu=process_time()-start)
    (root/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(proof,result['native_cpu'],result['score_cpu'])


if __name__=='__main__':
    import sys
    run(transfer.ROOT if '--transfer' in sys.argv else edit.ROOT)
