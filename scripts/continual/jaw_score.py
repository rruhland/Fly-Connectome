"""CL181. Predict calibration before any feedback from a new view."""
from pathlib import Path
from time import process_time
import numpy as np
from . import jaw_transfer as fit, jaw_views as views
from .jaw_views import ROOT, digest, _write, _read, render

ROLES = ('online','local','last','geometry','frozen','reset','wins','faults')
mae = fit.previous.mae


def reader(files):
    model = fit.prior.train(files)[0]['carry']
    origin = fit.drop.live.folder(0,'carry')/'grip-00.npz'
    files.add(origin)
    with np.load(origin) as f:
        return fit.Reader(f['rgb'],model)


def evaluate(seq,role,anchor,nominal,exclude=None,seed=0):
    mem = fit.Memory(role,anchor,seed)
    def probe():
        return mae([mem.predict(c)-y for c,y in nominal])
    start = probe()
    errors, impacts = [], []
    for i,(slot,cue,y,reading,legal) in enumerate(seq):
        if role=='reset' and i%4==0:
            mem = fit.Memory(role,anchor)
        errors.append(mem.predict(cue)-y)
        if slot==exclude:
            continue
        if i+1<len(seq):
            other,future,target,*_ = seq[i+1]
            assert other!=slot
            before = abs(mem.predict(future)-target)
        mem.observe(cue,reading,legal)
        if i+1<len(seq) and reading is not None:
            impacts.append((legal,before-abs(mem.predict(future)-target)))
    def effect(win):
        x = [z for w,z in impacts if w==win]
        return dict(n=len(x),gain=sum(v>1e-9 for v in x),loss=sum(v< -1e-9 for v in x),net=sum(x))
    return dict(errors=errors,mae=mae(errors),late=mae(errors[8:]),blocks=[mae(x) for x in np.reshape(errors,(4,4))],
                before=start,after=probe(),wins=effect(True),faults=effect(False))


def score(seq,anchor,nominal):
    def run(r,**kwargs):
        return evaluate(seq,r,anchor,nominal,**kwargs)
    scores = {r:run(r) for r in ROLES}
    control = [run('shuffle',seed=181000+k)['late'] for k in range(32)]
    held = [run('online',exclude=k)['errors'] for k in range(4)]
    held_errors = [held[s][i] for i,(s,*_) in enumerate(seq)]
    late = mae(held_errors[8:])
    m = scores['online']
    passed = (m['late']<=.7*min(*[scores[k]['late'] for k in ('local','last','frozen')],float(np.median(control)))
              and late<.04 and m['after']<=m['before']+.01)
    return dict(scores=scores,shuffle=control,excluded=held_errors,excluded_late=late,passed=passed,
                missing=sum(c.delta is None for _,c,*_ in seq))


def report():
    start = process_time()
    path = fit.drop.ROOT/'results.json'
    base = _read(path)
    assert all(digest(f)==h for f,h in base['pins'].items())
    files = {path,Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(k.__file__) for k in (fit,fit.previous,fit.prior,fit.ray,views,render))
    camera = reader(files)
    cpu,nominal,bank = 0.,[],{}
    for slot in range(4):
        probe = fit.prior.ROOT/f'first-{slot}.npz'
        meta = ROOT/f'views-{slot}.json'
        data = meta.with_suffix('.npz')
        files.update((probe,meta,data))
        with np.load(probe) as f:
            nominal.append((camera.decode(f['rgb']),fit.prior.TOOLS[slot]))
        m = _read(meta)
        assert all(digest(f)==h for f,h in m['pins'].items())
        cpu += m['cpu']
        with np.load(data) as f:
            for i,group in enumerate(f['rgb']):
                assert views.schedule()[m['indices'][i]]==(slot,i)
                r = base['rows'][4*slot+i]
                for j,rgb in enumerate(group[1:]):
                    bank[slot,i,j] = (slot,camera.decode(rgb),render.TOOLS[slot],r['angles'][1],r['legal'])
    groups = [score([bank[s,i,j] for s,i in views.schedule()],camera.mask,nominal) for j in range(2)]
    return dict(groups=groups,passed=all(p['passed'] for p in groups),cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for p in r['groups']:
        print(p['excluded_late'],np.median(p['shuffle']),p['missing'])
        for k,v in p['scores'].items():
            print(k,np.round(v['blocks']+[v['late'],v['after']],4))
        print(p['scores']['online'])
