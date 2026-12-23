"""CL717 paired synthetic visual waits and releases. No actuator."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import separation as gate, desk_camera_score as camera
from .flexible_desk import Vision, residual, optics

ROOT = Path('artifacts/cl717_separation')
FREE = ('drop','retreat','occluded','abort')
HELD = ('still','carry','gravity','hidden','slip','second')
ROLES = ('descent','veto_only','allowed')


class Offer:
    def __init__(self, seed, kind):
        rng = np.random.default_rng(seed)
        self.kind = kind
        self.start = np.r_[rng.uniform(-.012,.012,2), rng.uniform(.177,.244)]
        self.release = (.48 if kind=='abort' else 0.) if kind in FREE else None
        self.speed = rng.uniform(-.04,.04)
        self.lower = .036 if kind=='abort' else 0.
        self.arrival = np.sqrt((self.start[2]-self.lower-.026)/4.905)

    def sample(self,t):
        kind = self.kind
        elapsed = max(0.,t)
        hand, ball = self.start.copy(), self.start.copy()
        if kind in FREE:
            hand[2] -= min(self.lower,.48*elapsed)
            ball = hand.copy()
            u = max(0.,t-self.release)
            if kind=='retreat':
                hand[2] += min(.031,.22*u)
            if kind=='occluded' and .048<u<.084:
                ball = None
            elif u>self.arrival:
                ball = None
            else:
                ball[2] -= 4.905*u*u
                ball[1] += self.speed*u
        elif kind in ('carry','gravity','hidden','slip'):
            down = min(.1, .60*elapsed if kind=='carry' else 4.905*elapsed**2)
            if kind=='slip':
                down = min(.056, .26*elapsed)
            ball[2] -= down
            hand[2] -= down if kind!='slip' else max(.52*down, down-.0115)
            if kind=='hidden' and elapsed>0:
                hand = None
        return optics.Frame(ball,np.zeros(3),np.eye(3),hand)

    def overlay(self,k,t,image):
        # Added after decode as a sharp distractor. Original object remains visible.
        if self.kind=='second' and t>.040:
            import cv2
            point = self.start-optics.UP*(.050+min(.088,.75*(t-.040)))
            lens = self.rig.wrist(self.sample(t)) if k else self.rig.table()
            points = lens.sphere(point,.024)
            if points is not None:
                cv2.fillConvexPoly(image,np.rint(points).astype(np.int32),(14,116,227),cv2.LINE_AA)


def run(seed, mode, kind, model):
    rig,sensor = camera.fixture(mode)
    actor, old = gate.Clearance(), Vision()
    scene = Offer(seed,kind)
    scene.rig = rig
    images = gate.Images(rig,sensor,seed,model)
    trace, prefix = [], sha256()
    times = {k: None for k in ROLES}
    for i in range(-15, 28 if kind=='abort' else 15):
        now = i/30.
        for row, wrist in images.read(now,scene.sample,scene.overlay):
            if now<=0:
                prefix.update(row['image'].tobytes())
            arm = wrist['ball'] if wrist and now-wrist['stamp']<=.068 else None
            legacy = old.observe(row,arm)
            note = actor.observe(row,wrist,now)
            note.update(descent=bool(legacy and legacy['released']),ball=row['ball'],wrist=wrist)
            for role in ROLES:
                if note[role] and times[role] is None:
                    times[role] = now
            trace.append(note)
    return dict(seed=seed,mode=mode,kind=kind,times=times,prefix=prefix.hexdigest(),
                release=scene.release,contact=scene.release+scene.arrival if kind in FREE else None,
                trace=trace)


def generate(index):
    import cv2
    cv2.setNumThreads(1)
    model = residual.fit(residual.pairs()[:4],False)
    start = process_time()
    data = [run(71700+index,mode,kind,model) for mode in ('fast','moved') for kind in FREE+HELD]
    (ROOT/f'case-{index}.json').write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    print(index, 'Python CPU', process_time()-start)


def stats(rows,role):
    waits = [r for r in rows if r['kind'] in HELD]
    offers = [r for r in rows if r['kind'] in FREE]
    def wrong(r):
        t = r['times'][role]
        return t is not None and (r['release'] is None or t<r['release'])
    leads = [1000*(r['contact']-r['times'][role]) for r in offers
             if r['times'][role] is not None and not wrong(r)]
    return dict(waits=len(waits), offers=len(offers), false=sum(map(wrong,rows)),
                false_waits=sum(map(wrong,waits)), missed=sum(r['times'][role] is None for r in offers),
                before=sum(v>0 for v in leads), leads_ms=leads,
                lead_median=float(np.median(leads)) if leads else None,
                by_kind={kind:[r['times'][role] for r in rows if r['kind']==kind] for kind in FREE+HELD})


def score():
    paths = [ROOT/f'case-{k}.json' for k in range(4)]
    rows = [v for p in paths for v in json.loads(p.read_text())]
    out = {}
    for mode in ('fast','moved'):
        panel = [r for r in rows if r['mode']==mode]
        for seed in range(71700,71704):
            group = [r for r in panel if r['seed']==seed]
            assert tuple(r['kind'] for r in group)==FREE+HELD
            assert len({r['prefix'] for r in group})==1
        for r in panel:
            for k in ROLES:
                assert r['times'][k]==next((a['read'] for a in r['trace'] if a[k]),None)
        out[mode] = {role:stats(panel,role) for role in ROLES}
        for role,s in out[mode].items():
            print(mode,role,{k:v for k,v in s.items() if k not in ('by_kind','leads_ms')})
        print('positive separation',out[mode]['allowed']['by_kind'])
    out['keep'] = all(not m['allowed']['false'] and m['allowed']['before']>=12 for m in out.values())
    out['digests'] = {str(p):sha256(p.read_bytes()).hexdigest() for p in paths}
    (ROOT/'results.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    generate(int(sys.argv[1])) if len(sys.argv)>1 else score()
