"""CL344. Learn motor tracking error from visible contact, without native labels."""
from pathlib import Path
from time import process_time
import numpy as np
from . import long_attribution as study, contact_warning as forecast, contact_gain as sensor
from . import effect_servo as target
from .contact_warning import policy,motor,optics,digest,_read,_write

ROOT = Path('artifacts/cl344_drive_prediction')


class Readout:
    def __init__(self):
        self.precision = np.eye(5)
        self.total = np.zeros(5)
        self.mean = self.last = 0.
        self.count = 0

    def predict(self,feature,drive,current):
        return dict(adaptive=float(drive+feature@np.linalg.solve(self.precision,self.total)),
              request=float(drive),current=float(current),mean=float(drive+self.mean),
              last=float(drive+self.last))

    def update(self,feature,error):
        self.precision += np.outer(feature,feature)
        self.total += feature*error
        self.last = error
        self.count += 1
        self.mean += (error-self.mean)/self.count


def features(arm,shift,request,sign,previous,q,ref):
    _,f,aim,rate,clock = request
    x,v = forecast.at_clock(f,clock)
    n,want = target.effect(v,policy.flight.goal(x,sign,'gravity'),1.90)
    axis = 60*policy.control.lever(arm,aim,n,x-shift)
    remaining = clock-(round(clock)-6)
    speed = axis@rate
    current = axis@(q-previous)
    progress = axis@(aim-q)/remaining
    gap = axis@(aim-ref)/(remaining-2.)
    lag = axis@(ref-q)/2.
    # Ratios to the typical 1 m/s drive leave the unit prior interpretable.
    return np.array([1.,speed,current-speed,progress-speed,gap-lag]),speed,current,float(want)


def observation(arm,shift,history):
    poses = arm.pose(np.array([v[2] for v in history]))
    poses[:,:3] += shift
    return next(sensor.detect([v[1] for v in history],poses,0.),None)


def panel(games,actor,arm,shift):
    state = Readout()
    for g in games:
        requests = iter(g['requests'])
        offset = 0
        for point in g['points']:
            obs = point['obs']
            for leg,shot in enumerate(point['placements']['delivered']):
                r = next(requests)
                t = r['tick']-offset
                assert 0<=t<len(obs)
                _,x,q,ref = obs[t]
                request = forecast.request(actor,arm,dict(x=x,q=q,ref=ref),r)
                i = t+round(r['clock'])-6
                assert t<i<len(obs)
                features_now = np.array([obs[i-1][2],obs[i][2],obs[i][3]])
                phi,speed,current,want = features(arm,shift,request,r['sign'],*features_now)
                pred = state.predict(phi,speed,current)
                n = state.count
                stop = min(len(obs),i+18)
                hit = observation(arm,shift,obs[t:stop])
                label = None
                if hit is not None:
                    assert i<t+hit['read']<stop
                    label = float(hit['speed'])
                    state.update(phi,label-speed)
                # Evaluation labels play no part in the update.
                legal = shot['near_landed']
                own = not legal and point['terminal']['reason']=='own_half'
                yield dict(id=point['card']['id'],leg=leg,legal=legal,own=own,want=want,
                       pred=pred,n=n,speed=label,phi=phi.tolist(),decision=i,
                       read=None if hit is None else t+hit['read'],observed=stop-1)
            offset += len(obs)
        assert next(requests,None) is None


def stats(rows):
    scored = [r for r in rows if r['speed'] is not None and r['n']]
    def order(k):
        short = [r['want']-r['pred'][k] for r in rows if r['own']]
        legal = [r['want']-r['pred'][k] for r in rows if r['legal']]
        return float(np.mean([float(a>b)+.5*(a==b) for a in short for b in legal]))
    keys = rows[0]['pred']
    return dict(attempts=len(rows),updates=sum(r['speed'] is not None for r in rows),scored=len(scored),
        own=sum(r['own'] for r in rows),legal=sum(r['legal'] for r in rows),
        ranking={k:order(k) for k in keys},
        mae={k:float(np.mean([abs(r['pred'][k]-r['speed']) for r in scored])) for k in keys})


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,motor.BANK,optics.gap.DATA}
    files.update(Path(m.__file__) for m in (body,motor,motor.cam,motor.path,forecast,sensor,study,
                                           optics,target,policy,policy.flight,policy.table,policy.control))
    arm,actor = body.Arm(),motor.Motor(False)
    with np.load(optics.gap.DATA) as z:
        shift = z['shift']
    rows = []
    for j in range(2):
        path = study.ROOT/'frozen'/f'live-{j}.json.gz'
        files.add(path)
        d = _read(path)
        assert d['role']=='frozen' and d['panel']==j
        assert all(digest(k)==v for k,v in d['pins'].items())
        rows.append(list(panel(d['games'],actor,arm,shift)))
    panels = [stats(g) for g in rows]
    pooled = stats(rows[0]+rows[1])
    errors = pooled['mae']
    tests = dict(pooled=errors['adaptive']<=.9*errors['request'] and
                 all(errors['adaptive']<v for k,v in errors.items() if k!='adaptive'),
                 repeat=all(p['mae']['adaptive']<p['mae']['request'] for p in panels),
                 ranking=all(p['ranking']['adaptive']>=.70 for p in panels))
    return dict(panels=panels,pooled=pooled,tests=tests,passed=all(tests.values()),rows=rows,
            cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['tests'],r['pooled'])
    for p in r['panels']:
        print(p)
