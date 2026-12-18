"""CL581. Stress fresh timestamps with repeated imagery on a file-only motor."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import static_scene as job,mount_guard as mount,staggered_capture as capture
from .mount_guard_score import suite,guard,shadow,MS,drop

ROOT = Path('artifacts/cl581_static_scene')


def trial(root,record):
    rows = json.loads((root/'frames.json').read_text())
    ids = list(job.stamps(root,rows))
    h = sha256()
    ticks = len(record['history'])
    tail = 'tail.npy' if ticks%2 else f'{2*len(rows)}.npy'
    for name in [r['file'] for r in rows]+[tail]:
        h.update(np.load(root/name,allow_pickle=False).tobytes())
    assert h.hexdigest()==record['capture_sha256']
    full,_ = suite.inputs(record)
    cases = {}
    for frozen in (False,True):
        frames = []
        for r in rows[:30]:
            image = rows[0] if frozen else r
            frame = dict(r,file=image['file'],outside=image['outside'],wrist=image['wrist'])
            for camera in ('outside','wrist'):
                frame[camera+'_ready_ns'] = frame[camera+'_ns']+25*MS
            frame['ready_ns'] = max(frame['ready_ns'],frame['encoder_ns']+4*MS)
            frames.append(frame)
        data = dict(full,ticks=60,encoders=full['encoders'][:30])
        if frozen:
            data['encoders'] = [dict(row,q=data['encoders'][0]['q']) for row in data['encoders']]
        samples = guard.queue.extract(root,frames)
        pending,stats = guard.original.delivery(frames,samples,0,60,costs=[(2*MS,2*MS,MS)]*len(frames))
        screen = job.screen(job.stamps(root,frames))
        with mount.selected(0.,'online'):
            check = guard.check(data,pending,2*MS,cost=lambda t:(3*MS,2*MS))
            protected = guard.check(data,{},2*MS,cost=lambda t:(3*MS,2*MS)) if screen['first_pair'] is not None else check
        cases['repeated' if frozen else 'ordinary'] = dict(check=check,protected=protected,screen=screen,
            packets=len(pending),images=stats['images'])
    assert cases['repeated']['screen']['first_pair']==1 and not cases['repeated']['protected']['moves']
    return dict(cases,full_recording=job.screen(ids))


def report(roots):
    if len(roots)!=2:
        raise ValueError('Need the two CL466 local captures')
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',drop.source.FIT,drop.source.split.DATA,
             shadow.snapshot.ROOT/'table.npz',shadow.snapshot.ROOT/'checkpoint.json',
             Path(shadow.vision.vision.fast_white.__file__).with_suffix('.cpp')}
    files.update(Path(m.__file__) for m in (job,mount,capture,capture.audit,suite,guard,drop,drop.source,
        drop.source.reflex,drop.source.split,drop.study,shadow.snapshot,shadow,guard.dated,guard.original,
        guard.queue,guard.queue.start,guard.deferred_read,guard.compact_guard,guard.compact_guard.compact,
        shadow.vision,shadow.vision.vision,shadow.vision.vision.fast_white))
    rows = []
    for i,root in enumerate(roots):
        path = capture.study.ROOT/f'online-{i}.json.gz'
        files.add(path)
        record = capture.audit.load(path)[0]['record']
        rows.append(trial(root,record))
        print(i,rows[-1],flush=True)
    result = dict(cpu=process_time()-start,rows=rows,
                  pins={str(f.resolve().relative_to(Path.cwd())):shadow.snapshot.digest(f) for f in files})
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    report([Path(p) for p in sys.argv[1:]])
