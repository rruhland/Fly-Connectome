"""CL381. Execute the encoder policy within each native branch, including shifts."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import transverse as skill,swing_room as center
from .swing_room import job,digest,_write,_read

ROOT = Path('artifacts/cl381_transverse')
GAINS = np.array([0.,.25,-.25])
ROLES = ('center','correct','reverse')


def closed(sim,a,c,u,gains,advance,long):
    tr = None
    native = sim.trajectories
    def tap(buffer,*args,**kwargs):
        nonlocal tr
        tr = kwargs['traces']
        assert not buffer[:,:46,5].any()
        buffer[:,:46,5] = gains[:,None]
        return native(buffer,*args,**kwargs)
    # The captured trace contains the achieved five rates in the returned
    # output. The first trace row is reserved for the separation audit.
    with patch.object(sim,'trajectories',tap),patch.object(advance,'LEAD',14):
        out,pre = advance.extended(a,sim,c,False,np.repeat(u[None],len(gains),axis=0))
    rows = []
    for j,gain in enumerate(gains):
        present = np.isfinite(tr[j,1:46,6])
        n = int(present.sum())+1
        assert present[:n-1].all()
        q = np.vstack([c.args[1][:5],tr[j,1:n,6:11]])
        rows.append(dict(q=q.tolist(),u=out['rates'][j,:n].tolist(),gain=float(gain)))
    return out,pre,rows


def branch(t,long,a,sim,hand,s,u):
    args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
    assert not s['received'] and not s['latch']
    c = long.P.cache._Cut(s['state'],False,args)
    advance = job.native.advance
    out,pre,record = closed(sim,a,c,u,GAINS,advance,long)
    y = np.zeros((len(GAINS),3),bool)
    y[:,0] = out['legal']
    ids = np.flatnonzero(y[:,0])
    if len(ids):
        for i,dz in enumerate((-.001,.001),1):
            alt,_,logs = closed(sim,a,t.A.shifted(a,c,dz),u,GAINS[ids],advance,long)
            y[ids,i] = alt['legal']
            record.extend(logs)
    return dict(award=y,approach=out['approach'],pre=pre,departure=out['exit'],landing=out['landing']),record


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face,tt2160_deep_contact as view
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    path = center.ROOT/f'case-{slot}.json.gz'
    baseline = _read(path)
    assert all(digest(k)==v for k,v in baseline['pins'].items())
    files = {path,ROOT/'PROTOCOL.md',Path(__file__),job.motor.BANK,body.MODEL,job.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (skill,center,job,job.source,job.forecast,job.actor,job.actor.servo,
        job.native,job.native.advance,job.native.advance.a,job.access,job.native.source,body,t,t.A,
        long,long.C,long.C.B,long.C.L.F,view,face,long.P.E))
    arm,player,shift = body.Arm(),job.motor.Motor(False),job.load_shift()
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    base = long.C.B.inject
    rows = []
    try:
        with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),
              patch.object(long.C.B,'inject',lambda src:skill.inject(base(src)))):
            for (s,p,cue,j,r,h),b in zip(job.source.cases(slot,files),baseline['rows'],strict=True):
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                u = center.commands(player,h,center.requests(player,arm,shift,h,r))[-1]
                np.testing.assert_array_equal(u,b['u'][-1])
                with job.native.source.surface(a,sim,job.LEVELS['regular']):
                    out,logs = branch(t,long,a,sim,hand,s,u)
                values = job.measure(out,face)
                assert values[0]==b['outcomes'][-1]
                for v in logs:
                    expected = skill.replay(player.limits,s['ref'],u,np.array(v['q']),v['gain'])
                    np.testing.assert_allclose(expected,v['u'],rtol=0.,atol=1.e-10)
                rows.append(dict(id=b['id'],leg=j,sign=b['sign'],outcomes=values,logs=logs,
                                 awards=out['award'].tolist(),panel=slot//2,short=False))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
