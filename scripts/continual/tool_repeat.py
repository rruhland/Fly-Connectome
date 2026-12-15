"""CL247. Matched wrist changes at different magnitudes on the CL227 roster."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import tool_contrast_score as prior, tool_memory_score as score,recall_motor,recall_capture as camera
from .tool_contrast_score import job,SHIFTS,digest,_read,_write

ROOT = Path('artifacts/cl247_tool_repeat')
ANGLE = .13
archive = job.native.history
cut = archive.trial.cut


def cues(files):
    model = recall_motor.Motor(False)
    for game,(panel,path,g) in enumerate(cut.games(files)):
        for j,p in enumerate(g['points']):
            for k,w in enumerate(p['windows'][1:],1):
                tick,h = cut.capture.index(p,k)
                _,_,forecast = model.choose(h['x'],h['q'],h['ref'])
                yield (game,j,k),w['t']-tick,h,forecast


def run(slot):
    sys.setrecursionlimit(5000)
    import os
    import mujoco as mj
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    start = process_time()
    ref = camera.v.c.ROOT/'protocol.json'
    files = {ROOT/'PROTOCOL.md',Path(__file__),ref,recall_motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (job,job.native,archive,archive.trial,cut,cut.capture,cut.capture.signal,
                 job.access,job.access.stand,job.advance,job.advance.a,t,t.A,long,job.blade_rotation,job.half_table,
                 job.learner,recall_motor,recall_motor.cam,recall_motor.prior,camera,camera.v,camera.v.c))
    data,_ = archive.load(files)
    states = job.access.cases(files)
    bank = job.base.job.read(files)
    core = sorted(os.sched_getaffinity(0))[slot]
    a,body,sim,stock,guard,settings = job.setup(t,core,ANGLE*SHIFTS[slot]/job.STEP,files)
    a.streams = ('wrist',)
    a.model.camera('tt19_wrist').fovy[0] = 124.
    views = camera.v.c.WristViews(mj,a,dict(_read(ref)['camera'],vertical_fov_deg=124.),None)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i,(idx,lead,h,f) in enumerate(cues(files)):
            s = states.pop(idx)
            np.testing.assert_array_equal(data['index'][i],idx)
            assert data['lead'][i]==lead
            np.testing.assert_allclose(np.r_[h['q'],h['ref']],np.r_[s['q'],s['ref']],atol=1.e-10,rtol=0.)
            u,k = job.plans(bank,f,np.r_[h['q'][:5],h['ref'][:5]],lead+32)
            job.access.relocate(a,s,body,long,np.zeros(3))
            frame = camera.v.capture(mj,views,np.eye(3))
            mask = np.packbits(camera.red(frame),axis=-1)
            assert mask.shape==(288,48)
            if slot==0:
                original = data['commands'][i,:1,:lead+32]
                refout = job.grade(t,long,a,body,sim,guard,s,lead,original,True)
                np.testing.assert_array_equal(refout['approach'][0],data['approach'][i,0])
                np.testing.assert_array_equal(refout['outcome'][0,0],data['outcome'][i,0,0])
                assert refout['outcome'][0].all()==data['outcome'][i,0].all()
            out = job.grade(t,long,a,body,sim,guard,s,lead,u,True)
            if slot==0:
                out['branches'] += refout['branches']
            rows.append(dict(index=idx,launch=data['launch'][i],group=idx[0]//16,source=k,
                        forecast=f,mask=mask,u=np.pad(u,((0,0),(0,14-lead),(0,0))),**out))
    assert not states and len(rows)==62
    views.renderer.close()
    a.close()
    stock.close()
    t.L.P.S.M.WORLD[1].__exit__(None,None,None)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,angle=ANGLE*SHIFTS[slot],settings=settings,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(slot,len(rows),sum(r['valid'] for r in rows),round(process_time()-start,2),flush=True)


def load(files):
    old,train,_ = prior.load(files)
    data = []
    cpu = 0.
    for slot,step in enumerate(SHIFTS):
        path = ROOT/f'trial-{slot}.npz'
        d = job.native.checked(path,files)
        info = _read(path.with_suffix('.json'))
        assert info['angle']==ANGLE*step
        cpu += info['cpu']
        np.testing.assert_array_equal(d['award']!=0,d['outcome'][:,:,0])
        if slot:
            for name in ('index','launch','group','source','forecast','u'):
                np.testing.assert_array_equal(d[name],data[0][name])
        data.append(d)
    launches = data[0]['launch']
    assert len(set(launches))==28 and len(launches)==62
    assert not set(launches)&(set(train['launch'])|set(old[0]['launch']))
    assert not set(launches[data[0]['group']==0])&set(launches[data[0]['group']==1])
    return data,train,cpu


def report():
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(prior.__file__),Path(score.__file__),Path(score.agent.__file__)}
    tests,train,cpu = load(files)
    return dict(**score.evaluate(tests,train),cpu=cpu+process_time()-start,
        branches=sum(int(d['branches'].sum()) for d in tests),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        result = report()
        _write(ROOT/'results.json',result)
        score.display(result)
