"""CL1681. Post hoc linear sensitivity limits on the 2,216 practice rows only."""
from collections import Counter
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import face_stability as m, face_stability_score as study
from .face_stability import ROOT

LOCK = '72b2713a4c3f0fa72cdca92ecfdf30291f45e3a55fc3d38d3332ddb563c7d495'


def linear_floor(angle,gradient,command,protected):
    """Linearized optimum without a ridge or a requirement on drive variation."""
    from scipy.optimize import linprog
    rows = np.vstack((command,-command))
    res = linprog(gradient,A_ub=rows,b_ub=np.full(len(rows),.05),A_eq=protected,
                  b_eq=np.zeros(len(protected)),bounds=(None,None),method='highs-ds')
    if not res.success:
        return 0.,int(res.status)
    assert max(abs(protected@res.x))<1.e-6 and max(abs(command@res.x))<=.050001
    return float(max(0.,angle+res.fun)),0


def inspect(old,delta,f,ref,limits,kernel,arm,shift):
    def evaluate(codes):
        count = len(codes)//len(f)
        return m.movement(codes,np.repeat(f,count,0),np.repeat(ref,count,0),
                          limits,kernel,arm,shift)
    base = evaluate(old)
    large = [m.difference(base,evaluate(old+k*delta)) for k in (2,-2)]
    errors = {k:np.maximum(large[0][k],large[1][k])>v for k,v in
              dict(position=.00025,drive=.01,edit=.05,energy=1.1).items()}
    jac = np.pad(m.EPS*np.diag(m.SCALE),((0,0),(0,1)))
    sampled = evaluate((old[:,None]+np.vstack([jac,-jac])).reshape(-1,11))

    def slope(values):
        v = values.reshape(len(old),20,-1)
        return np.swapaxes(v[:,:10]-v[:,10:],1,2)/(2*m.EPS)
    angle = m.turn_degrees(base)
    grad = slope(m.turn_degrees(sampled))[:,0]
    cmd = slope(sampled['rate'])
    center = slope(sampled['protected'])
    for i in range(len(old)):
        floor,status = linear_floor(angle[i],grad[i],cmd[i],center[i])
        yield dict(angle=float(angle[i]),floor=floor,status=status,
                   rejected=[k for k,v in errors.items() if v[i]])


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    plan = ROOT/'CAPACITY.md'
    assert study.digest(plan)==LOCK
    path = ROOT/'capacity.json'
    if path.exists():
        raise FileExistsError(path)
    files = {plan,Path(__file__),ROOT/'results.json'}
    verified = json.loads((ROOT/'results.json').read_text())
    assert all(study.digest(k)==v for k,v in verified['pins'].items())
    keys,c,initial,_ = study.practice(files)
    arm = body.Arm()
    with np.load(study.LIMITS) as d:
        limits = d['limits'][:,:5]
    with np.load(study.SHIFT) as d:
        shift = d['shift']
    with np.load(ROOT/'edits.npz') as d:
        delta,kernel = d['delta'],d['filters']
    rows = []
    for a in range(0,len(keys),64):
        p = slice(a,a+64)
        rows.extend(inspect(c[p],delta[p],keys[p],initial[p],limits,kernel,arm,shift))
    angles = np.array([r['angle'] for r in rows])
    floors = np.array([r['floor'] for r in rows])
    data = dict(status=Counter(r['status'] for r in rows),fails=Counter(
        '+'.join(r['rejected']) for r in rows),old_median=float(np.median(angles)),
        optimistic_median=float(np.median(floors)),eligible=int(sum(floors<=.8*angles)))
    pins = {str(p.resolve().relative_to(Path.cwd())):study.digest(p) for p in files}
    path.write_text(json.dumps(dict(summary=data,rows=rows,pins=pins,cpu=process_time()),
                               allow_nan=False,separators=(',',':'))+'\n')
    print(data)


if __name__=='__main__':
    run()
