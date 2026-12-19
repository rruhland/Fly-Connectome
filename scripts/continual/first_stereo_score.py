"""CL607. Validate on simulated captures without storing calibration or frames."""
from pathlib import Path
from time import process_time
import json
import sys
from . import first_stereo as job, static_scene_score as old,view_swap
from .first_stereo import ROOT,guard,motor
from .static_scene_score import capture,shadow,suite,MS


def test_record(root,record):
    rows = json.loads((root/'frames.json').read_text())
    data,_ = suite.inputs(record)
    frames = []
    for row in rows[:30]:
        frame = dict(row)
        for camera in ('outside','wrist'):
            frame[camera+'_ready_ns'] = frame[camera+'_ns']+25*MS
        frame['ready_ns'] = max(frame['ready_ns'],frame['encoder_ns']+4*MS)
        frames.append(frame)
    assert job.content.screen(job.content.stamps(root,frames))['first_pair'] is None
    control = dict(data,ticks=60,encoders=data['encoders'][:30])
    samples = guard.queue.extract(root,frames)
    result = {}
    for key in ('normal','delayed'):
        edited = [(c,a,None if key=='delayed' and i<6 else b,t) for i,(c,a,b,t) in enumerate(samples)]
        result[key] = job.evaluate(frames,edited,control,'online',2*MS,0.,costs=[(2*MS,2*MS,MS)]*30,
                                   cost=lambda t:(3*MS,2*MS))
    assert not result['delayed']['early']['early_stereo'] or result['delayed']['early']['first']>10
    return result


def report(roots):
    begin = process_time()
    assert len(roots)==2
    evidence = view_swap.ROOT/'results.json'
    files = {Path(__file__),ROOT/'PROTOCOL.md',evidence,old.ROOT/'results.json',motor.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (job,motor,job.content,old,capture,suite,guard,guard.original,
                                             guard.queue,guard.shadow,motor.mount))
    rows = []
    for i,root in enumerate(roots):
        path = capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        r = capture.audit.load(path)[0]['record']
        old.trial(root,r)  # verifies capture hash against the pinned observations
        pair = test_record(root,r)
        rows.append(pair)
        print(i,[(k,v['early'],v['blocked']) for k,v in pair.items()],flush=True)
    cross = []
    for row in json.loads(evidence.read_text())['rows']:
        for k in ('original','swap'):
            v = row[k]
            trace = {2*i+4:view for i,view in enumerate(v['early_views']) if i}
            check = job.screen(trace,v['motion'])
            cross.append(dict(check,flights=v['flights']))
    assert len(cross)==16
    result = dict(rows=rows,cross=cross,cpu=process_time()-begin,
                  pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report([Path(k) for k in sys.argv[1:]])
