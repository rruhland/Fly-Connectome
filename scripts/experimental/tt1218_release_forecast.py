"""Predict the miss of the committed feedback drive from public release cues."""
from pathlib import Path
from time import process_time
import json
import sys
import numpy as np

from . import tt1217_lateral_transfer as panel, tt1201_direct_switch as control

P = panel.P
ROOT = Path('artifacts/tt1218_release_forecast')
PLAN = ROOT/'protocol.json'


def design():
    p = json.loads(panel.PLAN.read_text())
    files = [Path(f) for f in p['train'] + p['test'] if not f.startswith('artifacts/tt8')]
    assert all(panel.digest(f)==p['pins'][str(f)] for f in files)
    files += [P.model.MODEL, panel.PLAN, control.PLAN, control.N.PLAN]
    files += [Path(f).resolve().relative_to(Path.cwd()) for f in
              (__file__, panel.__file__, P.__file__, P.model.__file__, control.__file__, control.N.T.__file__,
               control.H.__file__, control.D.__file__, control.A.R.Q.__file__)]
    ROOT.mkdir(exist_ok=True)
    with PLAN.open('x') as f:
        json.dump(dict(games=[str(v) for v in files if v.suffix=='.gz'], pins={str(v):panel.digest(v) for v in files},
            method='Every slow action of the TT919 or later direct family in TT1217. Reconstruct '
            'the slow release using the public TT767 rule and the selected optical field. Require '
            'the first command to match. Use TT1065 and the projected plane crossing for the '
            'one committed TT888 movement after its adjustments. Compare to encoder-observed '
            'movement with the same optical input. Fit a ridge residual on TT957, TT969 and '
            'TT994 using all eligible approaches, also fit on wins only. Include both sides '
            'of the paddle error, time to contact and position. Compare to updated optical '
            'geometry without the fitted residual. Separately measure forecast discrepancies '
            'against the actual ball relative to the racket on measured contacts, for diagnosis only.',
            gate='For TT919/934/962 and TT1187/1203 separately require mean Euclidean forecast '
            'error under 25 mm. Require 10 percent better in both cohorts for extra calibration. '
            'Count activations on residuals beyond 76 mm after the existing motor correction. '
            'A further response requires matched physical checks first.'),f)


def release(ticks):
    for j in range(10, min(len(ticks),21)):
        x = ticks[j]['x']
        if x is not None and x[4]>.85:
            return None
        if x is not None and x[4]<-.85 and (control.D.remaining(x)<=6.5 or j==20):
            return j
    return None


def movement(motor, early, ticks, j):
    m = motor.early if early else motor.extra if control.H.high(ticks[10]['x']) else motor
    a, b = ticks[j-1:j+1]
    x = b['x']
    body = tuple(np.array(v) for v in (b['q'], a['q'], b['ref']))
    d = m.finish(x, *body)
    _, t, path = m.predict(x,*body,d)
    u = m.actor.act('optical',d[0],*body,m.limits)
    return m, d, t, path, u


def forecast(arm, ticks, j, path):
    # Only the camera available at release and the forward model of one drive.
    trajectory = [dict(q=q, x=ticks[j]['x']) for q in path]
    if ticks[j]['x'][5]<=-1.5:
        return None
    return P.intercept(arm,trajectory)


def observations(motor, arm, files):
    for f in files:
        study = int(f.split('/tt')[1].split('_')[0])
        for point,pt in enumerate(P.read(Path(f))['points']):
            for leg, (w,c) in enumerate(zip(pt['windows'],pt['credit'], strict=True)):
                e = c.get('eligibility') or {}
                if not e.get('slow'):
                    continue
                h = w['ticks']
                j = release(h)
                row = dict(study=study, file=f, point=point, leg=leg, launch=pt['card']['id'],
                           paid=c['legal'], release=j)
                if j is not None:
                    assert j==e['release']
                    m,d,t,path,u = movement(motor, bool(e.get('early')), h, j)
                    assert u.tolist()==pt['actions'][w['t']+j], row
                    obs = P.intercept(arm,h[j:])
                    pred = forecast(arm,h,j,path)
                    hit = pt['placements']['delivered'][leg]['near_contact']
                    if pred is not None and obs is not None:
                        v = h[j]['x']
                        row.update(target=obs.tolist(), predicted=pred.tolist(),
                                   feature=[1., *list(pred/76.), (t-6.)/3., v[0]/.30],
                                   measured=panel.check(arm,w,hit), t=t)
                yield row


def calibration(rows, wins):
    a = [r for r in rows if 'feature' in r and (not wins or r['paid'])]
    x = np.array([r['feature'] for r in a])
    y = np.array([np.subtract(r['target'],r['predicted']) for r in a])
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]), x.T@y)


def score(rows):
    usable = [r for r in rows if 'feature' in r]
    checked = [r for r in usable if r['measured'] is not None]
    results = {}
    for name in ('zero','predicted','wins','all'):
        def mean(data):
            return float(np.mean([np.linalg.norm(np.subtract(r['target'],r[name])) for r in data]))
        alerts = [r for r in usable if np.linalg.norm(r[name])>76.]
        results[name] = dict(mean=mean(usable),fault=mean([r for r in usable if not r['paid']]),
             win=mean([r for r in usable if r['paid']]), alerts=len(alerts),
             alerts_on_fault=sum(not r['paid'] for r in alerts),
             native_side_mae=float(np.mean([abs(r['measured']-r[name][1]) for r in checked])))
    return dict(n=len(rows), usable=len(usable), measured=len(checked), results=results)


def run():
    p=json.loads(PLAN.read_text())
    assert all(panel.digest(Path(f))==h for f,h in p['pins'].items())
    start=process_time()
    m=control.N.T.motor('prior')
    arm=P.model.Arm()
    rows=list(observations(m,arm,p['games']))
    def group(r):
        return 'train' if r['study'] in (957,969,994) else 'rapid' if r['study']>=1187 else 'other'
    train = [r for r in rows if group(r)=='train']
    weights = {k:calibration(train,k=='wins') for k in ('all','wins')}
    for row in rows:
        if 'feature' in row:
            row['zero']=[0.,0.]
            for k,w in weights.items():
                row[k]=(row['predicted']+row['feature']@w).tolist()
    stats={k:score([r for r in rows if group(r)==k]) for k in ('train','rapid','other')}
    print(stats,process_time()-start)
    with (ROOT/'summary.json').open('w') as f:
        json.dump(dict(protocol=panel.digest(PLAN),stats=stats,rows=rows,weights={k:w.tolist() for k,w in weights.items()},
                       cpu=process_time()-start),f)


if __name__=='__main__':
    for step in sys.argv[1:]:
        {'design':design,'run':run}[step]()
