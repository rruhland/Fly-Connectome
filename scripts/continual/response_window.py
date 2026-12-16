"""CL376. Exact feasibility of one preparation target for logged reference traces."""
from pathlib import Path
from time import process_time
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from . import drive_phase as phase,common_ready
from .drive_phase import old,paths,digest,_write

ROOT = Path('artifacts/cl376_response_window')


def box(start,warm,goal,room,limits):
    """Inverse image of the desired interval through saturated travel toward z."""
    stride,lo,hi = limits
    a,b = start-.8*stride*warm,start+.8*stride*warm
    left,right = goal-.8*stride*room,goal+.8*stride*room
    lower = np.where(a>=left-1.e-10,lo,np.maximum(lo,left))
    upper = np.where(b<=right+1.e-10,hi,np.minimum(hi,right))
    impossible = (a>right+1.e-10)|(b<left-1.e-10)
    return np.where(impossible,hi+1,lower),np.where(impossible,lo-1,upper)


def coverage(z,lower,upper):
    z = np.asarray(z)
    return np.all((lower<=z+1.e-7)&(upper>=z-1.e-7),axis=1)


def frontier(lower,upper,rescue,limits):
    n = len(lower)
    stride,lo,hi = limits
    I = np.repeat(np.eye(n),5,axis=0)
    axes = np.tile(np.eye(5),(n,1))
    A = np.block([[axes,-10*I],[-axes,-10*I]])
    b = np.r_[lower.ravel(),-upper.ravel()]-10.
    # Maximize preserved wins subject to at least k rescues, breaking ties by saves.
    curves = []
    for k in range(int(rescue.sum())+1):
        result = milp(np.r_[np.zeros(5),np.where(rescue,-1.,-10.)],
                integrality=np.r_[np.zeros(5),np.ones(n)],
                bounds=Bounds(np.r_[lo,np.zeros(n)],np.r_[hi,np.ones(n)]),
                constraints=[LinearConstraint(A,b,np.inf),
                             LinearConstraint(np.r_[np.zeros(5),rescue],k,np.inf)],
                options=dict(mip_rel_gap=0.))
        if result.status==2:
            break
        assert result.success
        z = result.x[:5]
        ok = coverage(z,lower,upper)
        np.testing.assert_array_equal(ok,result.x[5:]>.5)
        curves.append(dict(k=k,saved=int(sum(ok&rescue)),lost=int(sum(~ok&~rescue)),pose=z.tolist(),
                           compatible=np.flatnonzero(ok).tolist()))
    return curves


def examples(files,limits):
    outcomes = paths.load(files,phase.ROOT/'results.json')['rows']['both']
    targets = {tuple(r['key']) for r in outcomes if r['stable'] and not r['original']}
    assert len(targets)==6
    teachers = {}
    for i in range(4):
        for r in paths.load(files,phase.ROOT/f'case-{i}.json.gz')['rows']:
            key = (r['player'],r['launch'],r['leg'])
            if key in targets:
                teachers[key] = r['trials']['both']
    for i,role in enumerate(('center','frozen')):
        for g in paths.load(files,old.audit.job.game.ROOT/role/f'live-{i}.json.gz')['games']:
            p, = g['points']
            requests = g['requests']
            obs = p['obs']
            assert len(requests)==g['returns']+1
            for j,r in enumerate(requests[1:],1):
                key = (role,p['card']['id'],j)
                if j>=g['returns'] and key not in targets:
                    continue
                rescue = key in targets
                assert rescue==(j==g['returns'])
                start,cue = requests[j-1]['recovery'],r['tick']
                q = np.array(obs[start][3])
                first = next(t for t in range(start,cue+1) if obs[t][1] and obs[t][1][4]<-.85)
                at = r['tick']+r['clock']
                if rescue:
                    branch = teachers.pop(key)
                    at = branch['at']
                    assert start==branch['start']
                goals = {}
                for lead in (2,5):
                    end = round(at)-lead
                    assert start<=first<=cue<=end
                    goal = np.array(obs[end][3])
                    if rescue:
                        goal = q.copy()
                        for cmd in branch['actions'][:end-start]:
                            goal = np.clip(goal+limits[0]*cmd[:5],*limits[1:])
                    goals[lead] = goal
                yield dict(key=list(key),rescue=rescue,first=first,cue=cue,start=start,at=at,
                    ref=q,goals=goals,original={name:np.array(obs[t][3]) for name,t in [('first',first),('cue',cue)]})
    assert not teachers


def panel(rows,limits,lead,name):
    rescue = np.array([r['rescue'] for r in rows])
    def window(r):
        return box(r['ref'],r[name]-r['start'],r['goals'][lead],round(r['at'])-lead-r[name],limits)
    lower,upper = map(np.stack,zip(*(window(r) for r in rows)))
    def counts(ok):
        return [int(sum(ok&rescue)),int(sum(~ok&~rescue))]
    def reaches(r,z):
        width = (r[name]-r['start'])*limits[0]*.8
        return np.clip(z,r['ref']-width,r['ref']+width)
    def check(z):
        decision = np.stack([reaches(r,z) if z is not None else r['original'][name] for r in rows])
        excess = np.stack([abs(x-r['goals'][lead])/(.8*limits[0])-(round(r['at'])-lead-r[name])
                           for x,r in zip(decision,rows)])
        ok = (excess<=1.e-6).all(1)
        if z is not None:
            np.testing.assert_array_equal(ok,coverage(z,lower,upper))
        return dict(counts=counts(ok),shortfalls=np.maximum(excess[rescue],0.).tolist())
    curves = frontier(lower,upper,rescue,limits)
    for p in curves:
        assert check(p['pose'])['counts']==[p['saved'],p['lost']]
    conflicts = [np.argwhere(lower[:,j,None]>upper[None,:,j]+1.e-7).tolist() for j in range(5)]
    return dict(lead=lead,name=name,original=check(None),prior=check(common_ready.READY),curve=curves,
                conflicts=conflicts,passed=any(p['saved']>=3 and p['lost']<=1 for p in curves))


def report():
    start = process_time()
    motor = old.study.game.motor
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK}
    files.update(Path(m.__file__) for m in (motor,common_ready,paths,phase,old,old.audit))
    limits = motor.Motor(False).limits[:,:5]
    rows = list(examples(files,limits))
    groups = [panel(rows,limits,k,n) for k in (5,2) for n in ('first','cue')]
    return dict(cpu=process_time()-start,passed=groups[0]['passed'],panels=groups,
        rows=[{k:r[k] for k in ('key','rescue','first','cue','start','at')} for r in rows],
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(len(d['rows']),d['passed'],d['cpu'])
    for g in d['panels']:
        print(g['name'],g['lead'],g['original']['counts'],g['prior']['counts'],
              [(p['saved'],p['lost']) for p in g['curve']],[len(v) for v in g['conflicts']])
