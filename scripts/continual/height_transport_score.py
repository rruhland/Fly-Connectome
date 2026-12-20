"""CL663. Verify movement variation and simultaneous legal and stable recoveries."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import velocity_lessons_score as proof,height_transport as job
from .height_transport import ROOT,ROLES,DZ
from .bridge_score import stats


def physical(row,arm):
    t = round(row['key'][2]*60)
    if min(row['steps'][1:])<=t:
        return None
    q = np.array(row['q'])[1:,t-1:t+1]
    pose = arm.pose(q.reshape(-1,5)).reshape(len(q),2,6)
    speed = np.diff(pose[:,:,1],axis=1)[:,0]*60
    normal = pose[:,1,3:]
    degrees = np.degrees(np.arccos(np.clip(normal@normal[0],-1.,1.)))
    z = pose[:,1,2]
    return np.column_stack((1000*(z-z[0]),degrees,speed-speed[0]))[1:]


def measures(rows):
    awards = np.array([r['awards'] for r in rows],bool)[:,1:]
    hits = np.array([r['hit'] for r in rows])[:,1:]
    failed = ~awards[:,0,0]
    rescued = awards.all(2).any(1)&failed
    misses = int((rescued&~hits[:,0]).sum())
    first = np.array([r['game']<12 for r in rows])
    halves = [int(rescued[g].sum()) for g in (first,~first)]
    change = np.array([r['physical'] for r in rows if r['physical'] is not None])
    med = np.median(abs(change),axis=0)
    med[:,0] = np.median(change[:,:,0],axis=0)
    valid = (med[:,0]/(1000*DZ[1:])>=.5)&(med[:,1]<5.)&(med[:,2]<.3)
    a = np.array([r['choice'] for r in rows])
    result = stats(rows,ROLES)
    for k,index in [*zip(ROLES[1:],range(len(DZ))),('fixed',a)]:
        y = awards[np.arange(len(rows)),index]
        v = hits[np.arange(len(rows)),index]
        result.setdefault(k,{}).update(legal=int(y[:,0].sum()),hit=int(v.sum()),stable=int(y.all(1).sum()),
            saved=int((y[:,0]&failed).sum()),stable_saved=int((y.all(1)&failed).sum()),
            displaced=int((~y[:,0]&~failed).sum()))
    print(halves,misses,med)
    return dict(result=result,complete=len(change),halves=halves,noncontacts=misses,median=med.tolist(),
        legal_ceiling=int(awards[:,:,0].any(1).sum()),stable_ceiling=int(awards.all(2).any(1).sum()),
        passed=bool(valid.all() and min(halves)>=2 and sum(halves)>=6 and misses>=2))


def report():
    def pins(files):
        return proof.audit.pins(files|{Path(proof.__file__),Path(__file__)})
    def check(row,case,train,limits,model):
        r = proof.audit.check(row,case,train,limits,model)
        amount = r['key'][1]-np.median(model.keys[:,1])
        trace = physical(row,model.arm)
        return dict(r,physical=None if trace is None else trace.tolist(),choice=int(np.argmin(abs(DZ-amount))))
    with patch.multiple(proof,job=job,ROOT=ROOT,ROLES=ROLES,pins=pins,check=check,
                        measures=measures,forecast=lambda m:float(np.median(m.keys[:,1]))):
        proof.report()


if __name__=='__main__':
    report()
