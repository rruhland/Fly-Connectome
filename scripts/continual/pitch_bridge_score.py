"""Compare initial tool transfer with wrist calibration on consecutive active drops."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from . import pitch_bridge as original, same_handle as corrected, pitch_bridge_audit as audit
from .pitch_bridge import table,base,wrist,cpu
from .impact_frame import digest


def compare(a,b):
    delta = np.array(a)-b
    grouped = delta.sum(axis=1)
    return dict(delta=delta.tolist(),net=int(delta.sum()),without_best=int(delta.sum()-max(0,grouped.max())),
                gained=int(delta.clip(min=0).sum()),lost=int((-delta).clip(min=0).sum()),
                lost_starts=int(((np.array(a)==0)&(np.array(b)>0)).sum()),
                recovered=int(((np.array(b)==0)&(np.array(a)>0)).sum()),
                first=int(delta[:,0].sum()))


def stats(info,shared,mode):
    hits = np.array([v['runs'] for v in info])
    angles = [v['rows'][0]['ready']['error'] for v in info]
    motion = {}
    for field in ('issued','measured'):
        samples = [x['motion'][mode][field] for x in shared if x['motion'][mode] is not None]
        motion[field] = dict(seconds=sum(r['seconds'] for r in samples),
            quick=sum(r['fast'] for r in samples),turns=sum(r['reversals'] for r in samples),
            jerk_speed=float(np.mean([r['jerk_per_speed'] for r in samples])))
    return dict(hits=hits.tolist(),total=int(hits.sum()),early=hits.sum(axis=0).tolist(),
                reached=np.sum([v['reached'] for v in info],axis=0).tolist(),
                thresholds=np.sum([v['thresholds'] for v in info],axis=0).tolist(),
                error=float(np.mean(abs(np.array(angles)))),errors=angles,motion=motion,
                active=sum(v['active'] for v in info),receipts=sum(v['receipts'] for v in info))


def sources(job):
    from . import desk_cameras, unseen_mount, tool_frame_capture, ready_span_score,renew_motion_score
    files = {Path(__file__),job.ROOT/'PROTOCOL.md',job.SOURCE,base.ROOT/'results.json',
             base.original.untouched.learner.MODEL}
    files.update(Path(x.__file__) for x in (table,job,base,wrist,audit,audit.motion,desk_cameras,
                    unseen_mount,tool_frame_capture,ready_span_score,renew_motion_score))
    for key,v in json.loads((base.ROOT/'results.json').read_text())['pins'].items():
        if key.startswith('scripts/'):
            assert digest(key)==v,key
            files.add(Path(key))
    return files


def main(job):
    files = sources(job)
    src = json.loads(job.SOURCE.read_text())
    assert src['passed'] and all(digest(k)==v for k,v in src['pins'].items())
    model = json.loads(base.original.untouched.learner.MODEL.read_text())['models'][-1]
    consumed = 0.
    details = {m:[] for m in job.MODES}
    paired = []
    for g,group in enumerate(src['groups']):
        path = job.ROOT/f'cost-{g}.json'
        recorded = json.loads(path.read_text())
        assert all(digest(k)==v for k,v in recorded['pins'].items())
        files.update(map(Path,recorded['pins']))
        files.add(path)
        consumed += recorded['cpu']
        values = job.estimates(group)
        target = group['target']
        if job is corrected:
            target = job.desk_angle(target)
            assert recorded['handle']==job.geometry(group['target'])
        rows = {m:json.loads(gzip.decompress(job.path(g,m).read_bytes())) for m in job.MODES}
        for name,observations in rows.items():
            first = observations[0]
            assert first['x']==rows['vision'][0]['x'] and first['angle']==target
            observed = wrist.estimate(model,first['x']['wrist'])
            assert observed==recorded['raw'][name]
            assert first['estimate']==values.get(name,observed)
            details[name].append(audit.check(observations,g))
        paired.extend(audit.matched(rows))
        print(job.ROOT.name,g,[details[m][-1]['runs'] for m in job.MODES],flush=True)
    results = {m:stats(v,paired,m) for m,v in details.items()}
    comparisons = {m:compare(results['table']['hits'],s['hits']) for m,s in results.items() if m!='table'}
    passed = all(s['without_best']>0 and s['first']>=0 and not s['lost_starts']
                 for s in comparisons.values())
    doc = dict(results=results,pairs=paired,comparisons=comparisons,passed=passed,details=details,
               pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in sorted(files)},
               cpu=consumed+cpu())
    with (job.ROOT/'results.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')
    print(passed,comparisons,doc['cpu'])


if __name__=='__main__':
    main({'1489':original,'1490':corrected}[sys.argv[1]])
