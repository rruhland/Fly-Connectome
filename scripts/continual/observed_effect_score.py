"""CL411. Validate all observed effects, separating optical from native data."""
from pathlib import Path
import numpy as np
from . import observed_effect as model,observed_effect_capture as capture
from .observed_effect_capture import ROOT,trial,job,public,digest,_read,_write


def records(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    arm,shift = body.Arm(),job.load_shift()
    records = []
    cpu = 0.
    seen = {}
    for i in range(4):
        path = ROOT/f'case-{i}.json.gz'
        files.add(path)
        data = _read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        for row in data['rows']:
            key = row['id'],row['leg']
            assert key not in seen and row['i']%4==i
            seen[key] = row
    path = trial.ROOT/'case-0.json.gz'
    files.add(path)
    audit = []
    for sample in _read(path)['rows']:
        r = seen.pop((sample['id'],sample['leg']))
        assert r['i']==sample['i'] and r['ticks']>=16
        velocity = public.measure(arm,shift,r['obs'])
        if velocity is None:
            assert r['velocity'] is None
        else:
            np.testing.assert_array_equal(velocity,r['velocity'])
        records.append(({k:sample[k] for k in ('i','leg','id','query','before','fraction','draw','legal')},r['velocity']))
        v = sample['outcomes'][0]
        err = None
        if velocity is not None and v['hit']:
            err = float(np.linalg.norm(velocity-v['exit']))
        audit.append(dict(i=r['i'],leg=r['leg'],id=r['id'],visible=velocity is not None,hit=v['hit'],
                    won=r['won'],same=sample['legal']==r['won'],error=err))
    assert len(records)==81 and not seen
    return records,audit,cpu


def assess(coverage,loss):
    read = (coverage['visible']>=40 and coverage['median']<=.25 and coverage['mismatch']==0)
    return dict(read=read,play=read and loss is not None and loss[1]<min(loss[0],loss[2]))


def report():
    files = {Path(__file__),Path(model.__file__),Path(model.policy.__file__),Path(capture.__file__)}
    rows,audit,cpu = records(files)
    errors = [r['error'] for r in audit if r['error'] is not None]
    coverage = dict(visible=sum(r['visible'] for r in audit),won=sum(r['won'] for r in audit),
             readable_wins=sum(r['visible'] and r['won'] for r in audit),
             false=sum(r['visible'] and not r['hit'] for r in audit),
             hit=sum(r['hit'] for r in audit),median=float(np.median(errors)) if errors else 1.e6,
             mismatch=sum(not r['same'] for r in audit),min_ticks=min(r['ticks'] for i in range(4)
                 for r in _read(ROOT/f'case-{i}.json.gz')['rows']))
    signs = np.stack([r['draw'] for r,y in rows])
    visible = np.array([y is not None for r,y in rows])
    visibility = {str(v):visible.astype(int)@(signs==v)/(signs==v).sum(0) for v in (-1,1)}
    summary = {}
    if assess(coverage,None)['read']:
        learner,pred = model.learn(rows)
        later = [r for r in pred if r['i']>=12]
        summary = dict(predictions=pred,later=model.score(later))
    result = assess(coverage,summary['later']['mse'] if summary else None)
    return dict(coverage=coverage,visibility={k:v.tolist() for k,v in visibility.items()},cpu=cpu,audit=audit,
          decision=result,**summary,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['coverage'],d['cpu'],d['decision'],d.get('later'))
