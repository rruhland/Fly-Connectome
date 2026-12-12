"""Causal stroke initiation for a transferred early preparation and forward left movement."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt973_front_transfer as V
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

A,S,D = V.A,V.S,V.D
ROOT = Path('artifacts/tt974_front_trigger')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(V.PLAN)
    s = _read(V.ROOT/'summary.json')
    assert s['advance'] and s['raw']==4
    files = [Path(__file__),V.PLAN,V.ROOT/'summary.json']
    for i,h in enumerate(s['files']):
        f = V.path(i)
        assert _hash(f)==h
        files.append(f)
        row = _read(f)
        p['jobs'][i]['available'] = bool(row['raw'][1]['legal'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='Historical feasibility on all 13 TT973 cases. '
        'All four TT973 raw transfers came from the left lesson. '
        'Enact its prior posture from the outgoing public packet and '
        'use new stereo observations to recognize an incoming left '
        'ball. From the first incoming public estimate with vy below '
        '-3.4 m/s, y between 0 and 0.8 m, at most 24 controls projected '
        'to -1.08 m and lateral projection below -4 cm, replay '
        'the left skill directly. Otherwise hold position. Verify '
        'every trial against the same arrival and independent native '
        'suffix. Training cohort and previous outcomes known. Never '
        'a full player. Continuing from hold is outside this probe.',
        gate='At least three direct legal returns among the four '
        'available, at most one extra activation among other nine. '
        'If timing fails, measure timing tolerance before considering '
        'another approach. No cue tuning on this cohort.')
    _write(PLAN,p)


def trigger(x):
    if x is None or x[4]>=-3.4 or not 0<=x[1]<=.8:
        return False
    t = (-1.08-x[1])/x[4]
    return bool(60*t<=24 and x[0]+t*x[3]<-.04)


class Player:
    def __init__(self,p):
        self.posture = np.array(p['target'])
        self.movement = np.array(p['prior'][1]['tape'])
        self.index = None

    def step(self,x,ref,stride):
        if self.index is None:
            if not trigger(x):
                return np.r_[np.clip((self.posture-ref[:5])/stride[:5],-.8,.8),0.]
            self.index = 0
        if self.index>=len(self.movement):
            return np.zeros(6)
        self.index += 1
        return self.movement[self.index-1]


def play(a,obs,c,p):
    wide,rig,stride,lo,hi = obs
    k = c['k']
    pt = A.episode(c)
    t0 = pt['windows'][k-1]['outgoing'][0][0]
    eye = A.J.K.B.W.A.roi.observer(rig,a.control_dt,False,wide)
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    tape,history = [],[]
    actor = Player(p)
    fire = None
    for t in range(t0+170):
        _,x,_,_,_ = eye.step(t,wide,a.joints.copy())
        if t<t0:
            u = np.array(pt['actions'][t])
        else:
            if t==t0:
                assert x.tolist()==pt['windows'][k-1]['outgoing'][0][1] and x[4]>.85
            if t==pt['windows'][k]['t']-14:
                anchor = t
            u = actor.step(x,ref,stride)
            if actor.index==1:
                fire = t
            history.append(dict(x=None if x is None else x.tolist(),q=a.joints.tolist(),ref=ref.tolist()))
            tape.append(u.tolist())
        end,cap,info = A.O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        if t>=t0 and (end or sum(e['kind']=='legal_return' and e['side']==1 for e in a.events)>=k+2):
            break
    expected = A.J.K.B.W.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    got = A.J.K.B.W.A.receipts.arrival(a.events,a.point_placements()['delivered'][k])
    assert got==expected
    events = digest_json(a.events)
    paid = bool(A.O.rally_outcomes(a.events)[k]['legal'])
    return dict(t0=t0,fire=fire,shift=fire-anchor if fire is not None else None,tape=tape,history=history,
                receipt=got,events=events,paid=paid)


def path(i):
    return ROOT/f'run-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a,obs = S.M.WORLD[0]
    a.max_steps = 1000000
    for i,c in enumerate(p['jobs']):
        if i%3!=slot:
            continue
        f = path(i)
        if not f.exists():
            timer = process_time()
            with D.course(a),S.C.NEAR.local.partner.enabled([]):
                r = play(a,obs,c,p)
            with D.course(a),S.C.NEAR.local.partner.enabled([]):
                pt = A.episode(c)
                a.launch(pt['shot'],card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                for u in pt['actions'][:r['t0']]+r['tape']:
                    end,cap,_ = A.O.advance(a,np.asarray(u))
                assert digest_json(a.events)==r['events']
            _write(f,dict(protocol=_hash(PLAN),case=c,cpu=process_time()-timer,**r))
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        print(i,c['available'],z['shift'],z['paid'],flush=True)


def report():
    files,rows = [],[]
    for i,c in enumerate(_read(PLAN)['jobs']):
        f = path(i)
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==c
        files.append(_hash(f))
        rows.append([c['available'],z['shift'],z['paid']])
    hits = sum(a and b is not None and c for a,b,c in rows)
    extra = sum(not a and b is not None for a,b,c in rows)
    print(hits,extra)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,rows=rows,
        hits=hits,extra=extra,advance=hits>=3 and extra<=1))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
