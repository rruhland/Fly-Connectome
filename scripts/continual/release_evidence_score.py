"""CL583. First-request diagnostic on private capture fixtures, no device access."""
from pathlib import Path
from types import SimpleNamespace
from time import process_time,perf_counter_ns
import json
import sys
import numpy as np
from . import release_evidence as test,static_scene_score as prior
from .static_scene_score import shadow,guard,mount,suite,MS,capture

ROOT = Path('artifacts/cl583_release_evidence')
queue = guard.queue


def falling_sight(cam,p):
    x,y,z = cam.project(p)
    # Apparent area and centroid, matching the public sphere approximation.
    uv = (np.array([x,y])-cam.center)/cam.focal
    factor = .02**2/(z*z-.02**2)
    area = factor*np.sqrt(1+(1+factor)*(uv@uv))
    return SimpleNamespace(radius=float(cam.focal*np.sqrt(area)),center=cam.center+(1+factor)*cam.focal*uv)


def inputs(root,i,files):
    path = capture.study.ROOT/f'online-{i}.json.gz'
    files.add(path)
    d,_ = capture.audit.load(path)
    seq = json.loads((root/'frames.json').read_text())[:10]
    # CL581 already verified the digest. Require exactly the same bytes here.
    h = prior.sha256()
    complete = json.loads((root/'frames.json').read_text())
    list(prior.job.stamps(root,complete))
    tail = 'tail.npy' if len(d['record']['history'])%2 else f'{2*len(complete)}.npy'
    for name in [r['file'] for r in complete]+[tail]:
        h.update(np.load(root/name,allow_pickle=False).tobytes())
    assert h.hexdigest()==d['record']['capture_sha256']
    data,_ = suite.inputs(d['record'])
    data = dict(data,ticks=20,encoders=data['encoders'][:10])
    rows = [dict(r,outside_ready_ns=r['outside_ns']+25*MS,wrist_ready_ns=r['wrist_ns']+25*MS,
                 ready_ns=max(r['ready_ns'],r['encoder_ns']+4*MS)) for r in seq]
    rgb = np.load(root/rows[0]['file'],allow_pickle=False)
    samples = queue.extract(root,rows)
    return data,rows,rgb,samples


def alter(kind,seed,rows,rgb,samples):
    from scripts.experimental.tt1061_wrist_bounce import monocular
    if kind in ('real','replay'):
        return samples
    anchor = samples[0][0]
    if kind=='linear':
        origin = monocular(anchor[0],samples[0][1])
        return [(anchor,*[falling_sight(c,origin-[0,0,.55*row[k]*1.e-9]) for c,k in
                zip(anchor,('outside_ns','wrist_ns'),strict=True)],None) for row in rows]
    rng = np.random.default_rng(seed)
    fixed = {'held':(0,1),'held_wrist':(1,),'held_outside':(0,)}[kind]
    output = []
    before = {}
    for cams,a,b,_ in samples:
        pair = [a,b]
        restored = list(cams)
        for j in fixed:
            # Inject common-mode bounded sensor noise into detector inputs only.
            noise = rng.integers(-2,3,(*rgb[j].shape[:2],1),dtype=np.int16)
            sensor = np.clip(rgb[j]+noise,0,255).astype(np.uint8)
            stamp = prior.sha256(sensor.tobytes()).digest()
            assert before.get(j)!=stamp
            before[j] = stamp
            pair[j] = queue.vision.vision.sight(sensor)
            restored[j] = anchor[j]
        output.append((restored,*pair,None))
    return output


def trial(args,kind,seed,floor=None):
    data,rows,rgb,samples = args
    samples = alter(kind,seed,rows,rgb,samples)
    if kind not in ('real','replay'):
        data = dict(data,encoders=[dict(r,q=data['encoders'][0]['q']) for r in data['encoders']])
    costs = [(2*MS,2*MS,MS)]*len(rows)
    pending,stats = guard.original.delivery(rows,samples,0,data['ticks'],costs=costs)
    ends = list(queue.timeline(rows,costs,True))
    scheduled = [guard.original.exchange(r['outside_ns'],0) for r in rows]
    with mount.selected(0.,'online'):
        check = guard.check(data,pending,2*MS,cost=lambda t:(3*MS,2*MS))
    first = check['first']
    # Calibrate at the nominal exchange independently of any motor output.
    tick = 10 if floor is None else first
    entry = dict(kind=kind,seed=seed,first=first,packets=len(pending),accepted=False)
    if tick is None:
        return dict(entry,reason='no_proposal')
    deadline = shadow.clock(tick)
    before = perf_counter_ns()
    m = test.bearings(rows,samples,ends,scheduled,tick,deadline,queue.vision.vision.ray)
    if floor is None:
        return m
    reason = test.decision(m,floor)
    elapsed = perf_counter_ns()-before
    slack = guard.slack(deadline,data['encoders'][tick//2]['ready_ns'],
                  max(e for e,t in zip(ends,scheduled) if t<=tick),3*MS+elapsed,2*MS)
    return dict(entry,fit=m,reason=reason,elapsed=elapsed,slack=slack,accepted=reason=='falling' and slack>0)


def report(roots):
    assert len(roots)==2
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(test.__file__),Path(prior.__file__),prior.ROOT/'results.json'}
    baselines = json.loads((prior.ROOT/'results.json').read_text())
    assert all(shadow.snapshot.digest(Path(k))==v for k,v in baselines['pins'].items())
    rows = []
    for i,root in enumerate(roots):
        args = inputs(root,i,files)
        calibration = [trial(args,'held',58300+100*i+k) for k in range(4)]
        valid = [r['linear'] for r in calibration if 'linear' in r]
        floor = max([1.,*valid]) if len(valid)==4 else None
        print('calibration',i,len(valid),floor,flush=True)
        if floor is None:
            rows.append(dict(rig=i,calibration=calibration,passed=False))
            continue
        cases = [trial(args,k,58310+100*i+j,floor) for j,k in enumerate(
                   ('real','held','held','held','held','held_wrist','held_outside','linear','replay'))]
        pos,*neg,replay = cases
        assert pos.get('fit')==replay.get('fit') and pos['first']==replay['first']
        passed = pos['first']==10 and pos['accepted'] and all(not r['accepted'] for r in neg)
        rows.append(dict(rig=i,calibration=calibration,floor=floor,cases=cases,passed=passed))
        print(i,[(r['kind'],r['first'],r['reason'],r['slack'] if 'slack' in r else None) for r in cases],flush=True)
    stats = dict(rows=rows,cpu=process_time()-start,passed=all(r['passed'] for r in rows),
             pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report([Path(v) for v in sys.argv[1:]])
