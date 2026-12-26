"""CL1233. Continuous detector and memory checks across multiple attempts."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median
import subprocess
from time import process_time
from unittest.mock import patch

import cv2
from . import drop_session as app,passive_view_score as render

ROOT = Path('artifacts/cl1233_drop_session')


def sequence(g):
    blanks = []
    original = render.optics.Stream.image
    def frame(cam,t,sample):
        if not blanks:
            empty = replace(sample(0.),ball=None,fingers=None)
            blanks.append(original(cam,t,lambda stamp:empty))
        return original(cam,t,sample)
    with patch.object(render.optics.Stream,'image',frame):
        clips = list(render.sequence(g))
    fps = clips[0][0]['fps']
    # Extra negative uses the same start as the first attempt. The
    # entire contact window is hidden, so it must supply no lesson.
    bad = list(clips[0][1])
    for j in range(round(.48*fps),round(.68*fps)):
        bad[j] = blanks[0]
    attempts = [clips[4],clips[0],clips[1],(dict(case='gap'),bad),clips[2],clips[3],clips[5]]
    frames,truth = [],[]
    for meta,clip in attempts:
        frames.extend(blanks*5)
        truth.append(dict(meta,start=len(frames),end=len(frames)+len(clip)-1))
        frames.extend(clip)
    return frames,truth,fps


def check(report,truth):
    records = []
    count = 0
    for row in report['rows']:
        possible = [j for j,v in enumerate(truth) if v['start']<=row['start']<=v['end']]
        index = possible[0] if possible else None
        assert row['prior']==count
        if 'ratio' not in row:
            continue
        count += 1
        assert row['forecast']<row['low_frame']<row['peak_frame']<row['end']
        valid = index is not None and truth[index]['case']=='drop' and row['end']<=truth[index]['end']
        valid = valid and not any(r['index']==index for r in records)
        d = dict(index=index,valid=valid)
        if valid:
            d.update(j=truth[index]['j'],error=abs(truth[index]['expected']-row['ratio']),
                     **{k:abs(row[k]-row['observed']) for k in ('frozen','latest','predicted')})
        records.append(d)
    assert report['learned']==count
    return records


def trial(g):
    start = process_time()
    cv2.setNumThreads(1)
    frames,truth,fps = sequence(g)
    report = app.session(app.view.track(frames))
    d = dict(g=g,truth=truth,raw=report,graded=check(report,truth))
    if g==25:
        path = ROOT/'session.mp4'
        subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','640x480',
                        '-r',str(fps),'-i','pipe:0','-c:v','libx264','-threads','1','-crf','17',
                        '-pix_fmt','yuv420p','-movflags','+faststart',str(path)],
                       input=b''.join(x.tobytes() for x in frames),check=True)
        video = app.review(path)
        d.update(video=video,compressed=check(video,truth))
    return d,process_time()-start


def main():
    start = process_time()
    with ProcessPoolExecutor(2) as pool:
        results = list(pool.map(trial,range(24,32)))
    groups = [d for d,_ in results]
    rows = [r for d in groups for r in d['graded']]
    valid = [r for r in rows if r['valid']]
    stats = dict(used=len(valid),incorrect=len(rows)-len(valid),
                 median=median(r['error'] for r in valid) if valid else None,phase=[])
    for j in range(4):
        v = [r for r in valid if r['j']==j]
        stats['phase'].append(dict(n=len(v),**{k:mean(r[k] for r in v) if v else None
                                                for k in ('frozen','latest','predicted')}))
    src = render.ROOT/'results.json'
    files = {Path(__file__),Path(app.__file__),ROOT/'PROTOCOL.md',ROOT/'session.mp4',
             src,*map(Path,json.loads(src.read_text())['pins'])}
    cpu = sum(c for _,c in results)+process_time()-start
    d = dict(groups=groups,stats=stats,cpu=cpu,pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,groups[1]['compressed'],cpu)


if __name__=='__main__':
    main()
