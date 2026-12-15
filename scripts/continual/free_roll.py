"""CL189. All wrist rolls putting either blade face at a sampled ball position."""
from pathlib import Path
from time import process_time
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from . import folded_score as old
from .folded_score import trial,study,base,digest,_read,_write

ROOT = Path('artifacts/cl189_free_roll')
RADIUS = .076
OFFSET = .026
NAMES = ('interior','court','signed','court_signed',
         'rim','rim_court','rim_signed','rim_court_signed','unlimited')


def solve(d,u,n,lo,hi):
    # R n . (d - R u) = side * OFFSET for roll rotation R.
    side = np.array([1.,1.,-1.,-1.])
    distance = np.linalg.norm(d,axis=1)
    cosine = (side*OFFSET+n@u)/np.maximum(distance[:,None],1e-15)
    phase = np.arctan2(d[:,1],d[:,0])-np.arctan2(n[1],n[0])
    raw = phase[:,None]+np.arccos(np.clip(cosine,-1.,1.))*[1.,-1.,1.,-1.]
    roll = (raw+np.pi)%(2*np.pi)-np.pi
    idx,k = np.nonzero((abs(cosine)<=1.)&(roll>=lo)&(roll<=hi))
    return idx,roll[idx,k],side[k]


def faces(arm,bank,tree,limits,path):
    q,c,lat,vert = bank[:4]
    u,n = arm.coef[-2:].T
    # Triangle inequality on the roll-dependent center displacement.
    radius = np.hypot(OFFSET,RADIUS)+np.linalg.norm(u)+1.e-10
    for state in path:
        x,v = state[1:4],state[4:7]
        idx = np.asarray(tree.query_ball_point(x,radius),int)
        if not len(idx):
            continue
        delta = x-c[idx]
        d = np.column_stack([np.sum(delta*a[idx],axis=1) for a in (lat,vert)])
        i,r,side = solve(d,u,n,*limits[1:,4])
        if not len(i):
            continue
        a = q[idx[i]].copy()
        a[:,4] = r
        p = arm.pose(a)
        center,normal = p[:,:3],p[:,3:]*side[:,None]
        use = (normal[:,1]>0.)&(normal@v<-.45)&study.folded(a,center,arm.coef[:3,0])
        assert abs(np.sum((x-center)*normal,axis=1)-OFFSET).max()<1.e-10
        gap = np.linalg.norm(x-center-OFFSET*normal,axis=1)
        use &= gap<=RADIUS
        if use.any():
            yield np.column_stack([np.broadcast_to(state[:7],(use.sum(),7)),
                                   a[use],center[use],normal[use],gap[use]])


def speed_caps(rows,arm,limits,s):
    x,q = rows[:,1:4],rows[:,7:12]
    lo,hi = limits[1:,:5]
    lever = np.empty_like(q)
    for k in range(5):
        p = arm.pose(q+np.eye(5)[k]*1.e-5)
        direction = p[:,3:]*np.sign(p[:,4:5])
        lever[:,k] = (OFFSET-s.dot(x-p[:,:3],direction))*1.e5
    def cap(z):
        return s.dot(abs(z),np.minimum([4.,2.,2.,4.,4.],60*np.where(z>0,q-lo,hi-q)))
    return cap(lever),cap(-lever)


def departures(rows,arm,limits,s):
    x,v,n = rows[:,1:4],rows[:,4:7],rows[:,15:18]
    cap,reverse = speed_caps(rows,arm,limits,s)
    approach = s.dot(v,n)
    ok = np.zeros((len(rows),5),bool)
    for speed in np.arange(-20,43)*.05:
        o = v+(1.935*(speed-approach))[:,None]*n+[0.,.25,-.27]
        dt = (o[:,2]+np.sqrt(o[:,2]**2+19.62*(x[:,2]-.78)))/9.81
        land = x[:,:2]+o[:,:2]*(dt/(1+.09*dt*s.norm(o)))[:,None]
        net = -x[:,1]/np.maximum(.01,o[:,1]-.10)
        height = x[:,2]+net*(o[:,2]-4.905*net)
        court = ((land[:,1]>0)&(land[:,1]<1.37)&(abs(land[:,0])<.7625)&
                 (height>.9325)&(speed>approach))
        ok[:,4] |= court
        court &= (speed<=cap)&(-speed<=reverse)
        inside = court&(land[:,1]>.12)&(land[:,1]<1.23)&(abs(land[:,0])<.64)&(height>.96)
        if speed>=.25:
            ok[:,0] |= inside
            ok[:,1] |= court
        ok[:,2] |= inside
        ok[:,3] |= court
    strict = rows[rows[:,18]<=.065]
    ref = base.simple.candidates(strict,strict[:,7:12],limits,arm,SimpleNamespace(S=s))
    result = np.column_stack([ok[:,:4]&(rows[:,18:19]<=.065),ok])
    np.testing.assert_array_equal(rows[result[:,0]],ref[:,:19])
    return result


def run():
    from scripts.experimental import tt2190_speed_envelope as s
    start = process_time()
    _,b,_,_,files = trial.archives()
    rows,paths,limits,coef,_ = old.load(files)
    arm = s.body.Arm()
    arm.coef[:] = coef
    bank = study.focus(arm,s,*limits[1:,:5])
    tree = cKDTree(bank[1])
    saved = old.ROOT/'results.json'
    groups = _read(saved)
    files.update([ROOT/'PROTOCOL.md',Path(__file__),saved,s.body.MODEL])
    files.update(Path(m.__file__) for m in (s,s.body,study,old,base,base.simple,base.advance))
    result = {}
    for k in ('hard','check','other'):
        for i in groups[k]['ids']:
            p = paths[i]
            sel = (p[:,0]*60>=3)&(p[:,0]*60<=32)&(p[:,2]>=-1.82)
            hits = np.vstack([np.empty((0,19)),*faces(arm,bank,tree,limits,p[sel])])
            travel = hits[base.advance.travel(hits,b['at_cue'][i,:5],b['lead'][i]/60,s.SPEED)]
            totals = np.zeros(len(NAMES),int)
            for first in range(0,len(travel),16384):
                totals += departures(travel[first:first+16384],arm,limits,s).sum(0)
            result[str(i)] = dict(group=k,launch=rows[i]['launch'],face=len(hits),
                usable=int(sum(hits[:,18]<=.065)),travel=len(travel),
                travel_usable=int(sum(travel[:,18]<=.065)),**dict(zip(NAMES,totals.tolist())))
            print(i,len(hits),len(travel),totals,flush=True)
    gate = sum(r['rim_court_signed']>0 for r in result.values() if r['group']=='hard')
    assert result['17']['rim_court_signed']>0
    _write(ROOT/'results.json',dict(cases=result,hard=gate,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run()
