"""CL1825. Vary physical visibility during exposure without changing the tracker."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import side_enlargement as earlier
from .side_enlargement import prior,util

ROOT = Path('artifacts/cl1825_release_shadow')
MODES = ('original','color','pads','shade','both','slow')


def visibility(im,camera,frame,t,mode):
    """Screen-space occlusion by pads fixed to the releasing hand, in ball radii."""
    import cv2
    center = camera.project(frame.fingers[None])[0]
    radius = .5*np.ptp(camera.sphere(frame.fingers)[:,0])
    withdrawal = np.clip(t/(.122 if mode=='slow' else .064),0.,1.)
    ux,uy = center
    if mode in ('shade','both','slow'):
        # A soft penumbra falls across the upper half and edges of the held ball.
        a,b = np.rint(center-1.7*radius).astype(int).clip(min=0)
        c,d = np.rint(center+1.7*radius).astype(int)
        tile = im[b:d,a:c]
        y,x = np.ogrid[b:b+tile.shape[0],a:a+tile.shape[1]]
        x,y = (x-ux)/radius,(y-uy)/radius
        width = .55+1.05*withdrawal
        distance = np.maximum(abs(x)-width,-y-width)
        edge = np.clip(1.42-np.maximum(abs(x),abs(y)),0.,.26)/.26
        shadow = edge*np.clip(.5+distance/.27,0.,1.)
        tile[:] = np.rint(tile*(1-.85*shadow[:,:,None])).astype(np.uint8)
    if mode in ('pads','both','slow'):
        r = max(1,round(.46*radius))
        for side in (-1.,1.):
            x = round(ux+side*radius*(1.09+.9*withdrawal))
            v = round(uy-radius*(.04+.65*withdrawal))
            cv2.line(im,(x,round(uy-4.4*radius)),(x,v),(108,126,154),r*2,cv2.LINE_AA)


def expose(stream,frames,times,mode,t0):
    import cv2
    if mode in ('original','color'):
        return earlier.expose(stream,frames,mode,False)
    sensor,lens = stream.sensor,stream.rig.table()
    values = np.zeros_like(stream.background,np.float32)
    for frame,t in zip(frames,times,strict=True):
        im = stream.background.copy()
        prior.desk_cameras.paint(im,lens,stream.rig,frame)
        visibility(im,lens,frame,t-t0,mode)
        cv2.accumulate(im,values)
    raw = cv2.convertScaleAbs(values*(sensor.gain/sensor.samples))
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)[:,:,None].astype(np.float32)
    raw = np.clip(y+1.8*(raw-y),0,255).astype(np.uint8)
    noise = np.roll(stream.noise,23*stream.index,axis=0)
    im = cv2.add(raw,cv2.merge([noise]*3),dtype=cv2.CV_8U)
    im = cv2.GaussianBlur(im,(5,5),1.15)
    ok,packet = cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,sensor.quality])
    assert ok
    return cv2.imdecode(packet,cv2.IMREAD_COLOR)


def replay(mount,ident,obs,reads,prev):
    rig,sensor = prior.desk.fixture(mount)
    lens = rig.table()
    world = prior.desk.Reconstructed(obs,reads)
    stream = prior.desk_cameras.Stream(rig,sensor,False,ident+71100)
    track = {k:prior.desk_marks.PersistentStreak() for k in MODES}
    records = {k:[] for k in MODES}
    for j,z in enumerate(prev['original']):
        t = z['stamp']
        times = sensor.exposure(t)
        frames = [world(x) for x in times]
        center = lens.project(np.array([r.ball for r in frames])).mean(axis=0)
        np.testing.assert_allclose(center,z['label'],atol=1.e-10)
        for k in MODES:
            im = expose(stream,frames,times,k,world.t[0])
            ball = prior.ordinary(track[k],t,im)
            digest = sha256(im.tobytes()).hexdigest()
            if k in ('original','color'):
                assert digest==prev[k][j]['hash']
                assert (list(ball) if ball else None)==prev[k][j]['ball']
            last = records[k][-1]['ball'] if j else None
            error = float(np.linalg.norm(center-ball[:2])/z['physical']) if ball else None
            records[k].append(dict(z,ball=ball,error=error,hash=digest,
                                  repeated=bool(last and ball and last[2]==ball[2])))
        stream.index += 1
    return records


def growth(rows):
    traces = [r[5:] for r in rows]
    def detect(s):
        if not s[0]['ball'] or not all(q['ball'] for q in s):
            return None
        return float(max(q['ball'][2] for q in s)/s[0]['ball'][2])
    return [detect(s) for s in traces]


def summarize(rows):
    stats = earlier.summarize(rows)
    for k,v in stats.items():
        v['growth'] = growth([r[k] for r in rows])
        v['before'] = sum(b['pre']['detected'] for b in v['by_id'])
        v['held'] = sum(b['held'] for b in v['by_id'])
        v['pass'] = bool(v['ok'] and v['held']==40 and all(x is not None for x in v['growth'])
                         and v['center']==39 and all(v[s]<stats['color'][s] for s in ('a','b')))
    return stats


def main():
    import cv2
    cv2.setNumThreads(1)
    data,hashes = prior.study.sources()
    source = earlier.ROOT/'results.json.gz'
    prev = json.loads(gzip.decompress(source.read_bytes()))
    files = [ROOT/'PROTOCOL.md',Path(__file__),source,*[Path(m.__file__) for m in
             (earlier,prior,prior.study,prior.desk,prior.desk_cameras,prior.desk_marks,util)]]
    result,stats = {},{}
    for mount in prior.MOUNTS:
        rows = []
        for ident in range(51,59):
            groups = [[r for r in data[key] if int(r['id'])==ident] for key in ('optical','readings')]
            rows.append(replay(mount,ident,*groups,prev['observations'][mount][ident-51]))
        result[mount],stats[mount] = rows,summarize(rows)
        print(mount,[(k,stats[mount][k]['matched']) for k in MODES],process_time(),flush=True)
    out = dict(sources=hashes,pins=util.pins(files),stats=stats,observations=result,
               cv2=cv2.__version__,cpu=process_time())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False,default=lambda x:x.tolist(),separators=(',',':')).encode(),mtime=0))


if __name__=='__main__':
    main()
