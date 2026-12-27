"""CL1681. Post hoc response check using the different movements actually issued by CL486."""
from pathlib import Path
import json

import numpy as np

from . import face_stability as m, face_stability_score as study


def compare(arm,predicted,observed):
    def geometry(x):
        y = arm.pose(x)
        turn = np.degrees(2.*np.arcsin(min(1.,.5*np.linalg.norm(y[2,3:]-y[0,3:]))))
        return y[1,:3],turn
    point,angular = geometry(predicted)
    goal,true = geometry(observed)
    return dict(center_mm=float(1000*np.linalg.norm(point-goal)),
                turn_error_deg=float(abs(angular-true)))


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    out = m.ROOT/'calibration.json'
    if out.exists():
        raise FileExistsError(out)
    evidence = m.ROOT/'results.json'
    files = {Path(__file__),evidence}
    assert all(study.digest(k)==v for k,v in json.loads(evidence.read_text())['pins'].items())
    games = study.read(study.HELD,files)['games']
    with np.load(m.ROOT/'edits.npz') as edits:
        kernels = dict(filtered=edits['filters'],rigid=np.ones((5,1)))
    with np.load(study.LIMITS) as data:
        limits = data['limits'][:,:5]
    arm = body.Arm()
    rows = []
    for game in games:
        p, = game['points']
        for j,r in enumerate(game['requests']):
            t = r['clock']
            obs = p['obs'][r['tick']:r['tick']+47]
            row = dict(launch=p['card']['id'],leg=j,usable=(t>=2 and t+1<=len(obs)-1))
            rows.append(row)
            if not row['usable']:
                continue
            q,ref = np.array([o[2:] for o in obs]).transpose(1,0,2)
            action = np.diff(ref,axis=0)/limits[0]
            times = t+np.arange(-1,2)
            actual = np.array([np.interp(times,np.arange(len(q)),axis) for axis in q.T]).T
            for name,h in kernels.items():
                predicted = m.samples(action[None],ref[:1],np.array([t]),limits,h)[0,1:4]
                row[name] = compare(arm,predicted,actual)
    assert len(rows)==93
    summary = {k:{f:float(np.median([r[k][f] for r in rows if r['usable']]))
                   for f in ('center_mm','turn_error_deg')} for k in kernels}
    print(sum(r['usable'] for r in rows),summary)
    pins = {str(p.resolve().relative_to(Path.cwd())):study.digest(p) for p in files}
    out.write_text(json.dumps(dict(pins=pins,rows=rows,medians=summary),
                              allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    run()
