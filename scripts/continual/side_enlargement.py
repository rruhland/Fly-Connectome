"""CL1809. Physical calibration and color stress on reconstructed side-camera frames."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import desk_evidence_render as prior, side_realism as util

ROOT = Path('artifacts/cl1809_side_enlargement')
MODES = ('original','dark','color','both')


def occlude(image,outline):
    """Finger pads viewed against a held ball. No changes to free motion."""
    import cv2
    a,b = outline.min(0)
    c,d = outline.max(0)
    w = c-a
    for x0,x1 in ((a-.45*w,a+.175*w),(c-.175*w,c+.45*w)):
        cv2.rectangle(image,(round(x0),round(b-w)),(round(x1),round(d+.12*w)),
                      (108,126,154),-1)


def expose(stream,frames,mode,gripped):
    import cv2
    sensor = stream.sensor
    lens = stream.rig.table()
    values = np.zeros_like(stream.background,np.float32)
    bg = stream.background
    if mode in ('dark','both'):
        bg = np.full_like(bg,37)
    for frame in frames:
        im = bg.copy()
        prior.desk_cameras.paint(im,lens,stream.rig,frame)
        if gripped:
            occlude(im,lens.sphere(frame.ball))
        cv2.accumulate(im,values)
    raw = cv2.convertScaleAbs(values*(sensor.gain/sensor.samples))
    if mode in ('color','both'):
        y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)[:,:,None].astype(np.float32)
        raw = np.clip(y+1.8*(raw-y),0,255).astype(np.uint8)
    noise = np.roll(stream.noise,23*stream.index,axis=0)
    im = cv2.add(raw,cv2.merge([noise]*3),dtype=cv2.CV_8U)
    im = cv2.GaussianBlur(im,(5,5),1.15)
    ok,packet = cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,sensor.quality])
    assert ok
    return cv2.imdecode(packet,cv2.IMREAD_COLOR)


def record(mount,ident,obs,reads,archive):
    rig,sensor = prior.desk.fixture(mount)
    lens = rig.table()
    world = prior.desk.Reconstructed(obs,reads)
    stream = prior.desk_cameras.Stream(rig,sensor,False,ident+71100)
    keys = {m+('-grip' if v else ''):(m,v) for m in MODES for v in (False,True)}
    trackers = {k:prior.desk_marks.PersistentStreak() for k in keys}
    results = {k:[] for k in keys}
    t0 = float(obs[0]['frame_ms'])/1000
    times = [(t0-.032*j,None) for j in range(5,0,-1)]
    times += [(float(r['frame_ms'])/1000,r) for r in obs if float(r['read_ms'])<150]
    for j,(t,r) in enumerate(times):
        frames = [world(x) for x in sensor.exposure(t)]
        assert all(f.ball is not None for f in frames)
        truth = lens.project(np.array([f.ball for f in frames])).mean(axis=0)
        sz = np.mean([np.ptp(lens.sphere(f.ball)[:,0])*.5 for f in frames])
        cache = {}
        for role,(mode,grip) in keys.items():
            k = mode,grip and r is None
            if k not in cache:
                cache[k] = expose(stream,frames,*k)
            im = cache[k]
            track = trackers[role]
            ball = prior.ordinary(track,t,im)
            if role=='original':
                assert np.array_equal(im,stream.image(t,world))
                if r is not None:
                    a = archive['frames'][ident-51][j-5]
                    assert (ball[2]/archive['held_px'][ident-51] if ball else None)==a['ratio']
            old = results[role][-1]['ball'] if j else None
            results[role].append(dict(stamp=t,ball=ball,hash=sha256(im.tobytes()).hexdigest(),
                physical=float(sz),label=truth.tolist(),ratio=float(r['ball_radius_ratio']) if r else None,
                early=float(r['read_ms'])>=0 if r else None,
                error=float(np.linalg.norm(truth-ball[:2])/sz) if ball else None,
                repeated=bool(old and ball and ball[2]==old[2])))
        stream.index += 1
    return results


def measure(obs):
    held = [x['ball'][2] for x in obs[:5] if x['ball']]
    ref = float(np.median(held)) if held else None
    def size(x):
        return x['ball'][2]/ref if x['ball'] and ref else None
    def count(data):
        visible = [x for x in data if size(x)]
        return dict(n=len(data),detected=len(visible),
            mae=float(np.mean([abs(size(x)-x['ratio']) for x in visible])) if visible else None,
            large=sum(size(x)>=1.45 for x in visible),
            matched=sum(size(x)>=1.45 and x['ratio']>=1.45 for x in visible),
            disagreements=sum((.65<size(x)<1.45)!=(.65<x['ratio']<1.45) for x in visible),
            repeat=sum(x['repeated'] for x in visible),
            large_repeat=sum(size(x)>=1.45 and x['repeated'] for x in visible),
            enlarged=sum(size(x)>1 for x in visible),center=sum(x['error']<=.5 for x in visible))
    return dict(reference=ref,held=len(held),pre=count([x for x in obs[5:] if not x['early']]),
                early=count([x for x in obs[5:] if x['early']]))


def summarize(data):
    profiles = {k:[measure(s[k]) for s in data] for k in data[0]}
    out = {}
    for k,p in profiles.items():
        def mae(section,batch):
            ms = [r[section]['mae'] for r in batch if r[section]['mae'] is not None]
            return float(np.mean(ms)) if ms else None
        m = {v:sum(x['early'][v] for x in p) for v in p[0]['early'] if v!='mae'}
        out[k] = dict(**m,pre=mae('pre',p),mae=mae('early',p),a=mae('early',p[:4]),
              b=mae('early',p[4:]),calibrated=sum(r['held']>0 for r in p),by_id=p)
    for k,m in out.items():
        m['ok'] = bool(m['detected']==39 and m['pre'] is not None and m['pre']<.12 and
            m['matched']>=6 and m['large']-m['matched']<=3 and all(
                m[half]<out['original'][half] for half in ('a','b')))
    return out


def main():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    data,hashes = prior.study.sources()
    files = [ROOT/'PROTOCOL.md',Path(__file__),*[Path(m.__file__) for m in
                   (prior,prior.study,prior.desk,prior.desk_cameras,prior.desk_marks,util)]]
    observations,stats = {},{}
    for mount in prior.MOUNTS:
        files.append(prior.desk.ROOT/f'{mount}.json')
        archive = json.loads(files[-1].read_bytes())
        rows = []
        for ident in range(51,59):
            groups = [[r for r in data[key] if int(r['id'])==ident] for key in ('optical','readings')]
            rows.append(record(mount,ident,*groups,archive))
        observations[mount] = rows
        stats[mount] = summarize(rows)
        for k,x in stats[mount].items():
            print(mount,k,*[round(x[j],4) if x[j] is not None else '-' for j in
                    ('mae','pre','detected','enlarged','large','matched','center','large_repeat')],flush=True)
    out = dict(sources=hashes,pins=util.pins(files),stats=stats,observations=observations,
               cv2=cv2.__version__,cpu=process_time()-start)
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False,separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    main()
