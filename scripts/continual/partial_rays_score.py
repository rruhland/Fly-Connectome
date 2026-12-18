"""CL584. Simulated file replay and four re-rendered early camera prefixes."""
from contextlib import ExitStack
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import release_evidence_score as prior, partial_rays as job, fixed_retest as held
from .release_evidence_score import capture,shadow,queue,suite,MS,test

ROOT = Path('artifacts/cl584_partial_rays')


def prefix(i,files):
    from scripts.experimental import tt19_so101 as arm,tt1060_bounce_world as env
    from . import achieved_drop as base
    source = held.source
    study = held.prior.study
    path = held.ROOT/f'fixed-{i}.json.gz'
    files.add(path)
    files.update(Path(m.__file__) for m in (arm,env,base,study,source,source.job,source.views,source.prior,study.trials))
    d,_ = capture.audit.load(path)
    profile = Path(os.environ['WRIST_PROFILE'])
    assert d['profile_sha256']==base.digest(profile)
    rig,roll,(release,params) = held.condition(i)
    case = (study.sim.design.Case,study.Changed)[i//2](**d['case'])
    rows,samples,images = [],[],[]
    history = d['record']['history']
    camera = source.job
    with ExitStack() as stack:
        stack.enter_context(patch.dict(source.views.RIGS,dict(zip(('high','shifted'),source.prior.RIGS))))
        stack.enter_context(patch.object(type(case),'condition',lambda _:params))
        with patch.object(arm,'_BLADE_TWIST',arm._BLADE_TWIST+np.deg2rad(roll)):
            a,_,_ = study.trials.worlds(stack,base,case,profile,rig)
        def drop():
            a.arena.ball[:] = env.CENTER+release[0]
            a.arena.velocity[:] = release[1]
        with patch.object(a.arena,'_opening',drop):
            a.reset(case.seed)
        wrist = {}
        prev = None
        for t in range(20):
            q = a.arena.joints[:5].copy()
            np.testing.assert_array_equal(q,history[t][1])
            if not t%2:
                outer = a.rgb()['left'].copy()
                lens = a._lenses['left']
            else:
                hand = a.rgb()['wrist'].copy()
                wc = a._wrist.at(camera.sensor.encoder(q))
                u,v = map(camera.vision.sight,(outer,hand))
                wrist[t] = None if v is None else camera.vision.ray(wc,v)
                pos = camera.vision.estimate(lens,u,wrist,t-1,'aligned')[0]
                if t+3<20:
                    packet = history[t+3][0]
                    if pos is not None and prev is not None:
                        np.testing.assert_array_equal(np.r_[pos,(pos-prev)*30],packet)
                    else:
                        assert packet is None
                prev = pos
                outside,inside = shadow.clock(t-1),shadow.clock(t)
                rows.append(dict(outside_ns=outside,wrist_ns=inside,encoder_ns=inside,ready_ns=shadow.clock(t+1),
                                 outside_ready_ns=outside+25*MS,wrist_ready_ns=inside+25*MS))
                samples.append(((lens,wc),u,v,None))
                images.append(np.stack([outer,hand]))
            assert not a.step(d['record']['tape']['actions'][t])
    data,_ = suite.inputs(d['record'])
    return (dict(data,ticks=20,encoders=data['encoders'][:10]),rows,images[0],samples),images


def audit(args,images,index):
    data,rows,rgb,samples = args
    valid = [i for i,(_,a,b,_) in enumerate(samples[:4]) if a is not None and b is not None]
    if not valid:
        return dict(index=index,passed=False,reason='no_common_frame')
    j = valid[0]
    original = prior.alter
    def altered(kind,seed,seq,pair,s):
        if kind=='visible':
            return original('held',seed,seq,images[j],[s[j]]*len(seq))
        if kind=='one':
            mixed = list(s)
            # Hold only the fourth wrist observation with a small sensor change.
            sensor = images[2][1]
            noise = np.random.default_rng(seed).integers(-2,3,(*sensor.shape[:2],1),dtype=np.int16)
            sight = queue.vision.vision.sight(np.clip(sensor+noise,0,255).astype(np.uint8))
            mixed[3] = (s[3][0],s[3][1],sight,None)
            return mixed
        return original(kind,seed,seq,pair,s)
    with patch.object(test,'bearings',job.bearings),patch.object(prior,'alter',altered):
        seed = 58400+100*index
        cal = [prior.trial(args,'visible',seed+k) for k in range(4)]
        if not all('linear' in c for c in cal):
            return dict(index=index,passed=False,reason='uncalibrated',calibration=cal)
        floor = max(1.,max(c['linear'] for c in cal))
        cases = [prior.trial(args,k,seed+10+i,floor) for i,k in enumerate(
                ('real','held','held','held','held','visible','held_outside','held_wrist','linear','one','replay'))]
    pos,*neg,one,replay = cases
    passed = pos['first']==10 and pos['accepted'] and replay['reason']=='falling' and not any(c['accepted'] for c in neg)
    return dict(index=index,passed=passed,common=j,floor=floor,calibration=cal,cases=cases)


def report(roots):
    assert len(roots)==2
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),Path(prior.__file__),Path(test.__file__),
             Path(held.__file__),prior.ROOT/'results.json'}
    start = process_time()
    rows = []
    for i in range(6):
        if i<2:
            args = prior.inputs(roots[i],i,files)
            images = [np.load(roots[i]/r['file'],allow_pickle=False) for r in args[1]]
        else:
            args,images = prefix(i-2,files)
        row = audit(args,images,i)
        rows.append(row)
        print(i,row['passed'],row.get('reason'),[(c['kind'],c['first'],c['reason']) for c in row.get('cases',[])],flush=True)
    result = dict(rows=rows,passed=all(r['passed'] for r in rows),cpu=process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
