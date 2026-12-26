"""CL1230. Check passive film estimates on missing releases and original detections."""
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import subprocess

import cv2
from . import partial_view as app,passive_view_score as render,passive_challenge as old

ROOT = Path('artifacts/cl1230_partial_view')


def challenge(group):
    start = process_time()
    rows = []
    name,role = old.SETS[group]
    for g in range(4):
        p = ROOT.parent/f'cl{name}/part-{g}.json.gz'
        with gzip.open(p) as f:
            history = [r for r in json.load(f) if r['role']==role]
        for r in history:
            marks = [(f['ball'],f['face']) for f in r['detections']]
            times = [f['gate']['stamp'] for f in r['detections']]
            timed = app.History().observe_clip(marks,times)
            uniform = app.History().observe_clip(marks)
            rows.append(dict(group=group,g=g,seed=r['seed'],timed=timed,uniform=uniform))
    return rows,process_time()-start


def trial(g):
    start = process_time()
    cv2.setNumThreads(1)
    memory = app.History()
    rows = []
    for sample,frames in render.sequence(g):
        fps = sample['fps']
        # Start the clip at 400 ms. Release is between 290 and 330 ms.
        frames = frames[round(.4*fps):]
        result = memory.observe_clip(app.held.track(frames))
        if g==13 and sample['j']==0:
            path = ROOT/'late.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x480',
                            '-r',str(fps),'-i','pipe:0','-c:v','libx264','-threads','1',
                            '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],
                           input=b''.join(frame.tobytes() for frame in frames),check=True)
        rows.append(dict(sample,result=result))
    return rows,process_time()-start


def main():
    start = process_time()
    src = old.ROOT/'results.json'
    archive = json.loads(src.read_text())
    with ProcessPoolExecutor(4) as pool:
        cases = list(pool.map(trial,range(12,24)))
        tests = list(pool.map(challenge,range(len(old.SETS))))
    clips = [r for batch,_ in cases for r in batch]
    score = render.grade(clips)
    # Every new room changes at drop three. No stable-room subset here.
    score['scores'].pop('later')
    print(score,flush=True)
    rows = []
    for r,s in zip(archive['rows'],[r for batch,_ in tests for r in batch],strict=True):
        assert all(r[k]==s[k] for k in ('seed','group','g'))
        rows.append(dict(r,**s))
    grades = {}
    for mode in ('timed','uniform'):
        grades[mode] = []
        for later in (False,True):
            v = [dict(r,peak=r[mode].get('ratio'),issue=r[mode].get('issue'))
                 for r in rows if (r['group']>=4)==later]
            result = old.grade(v)
            print(mode,later,result['all'],result['held'],result['active'],result['issues'])
            grades[mode].append(result)
    files = {Path(__file__),Path(app.__file__),ROOT/'PROTOCOL.md',ROOT/'late.mp4',
             src,*map(Path,archive['pins'])}
    cpu = sum(c for _,c in cases+tests)+process_time()-start
    d = dict(clips=clips,score=score,rows=rows,grades=grades,cpu=cpu,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(cpu)


if __name__=='__main__':
    main()
