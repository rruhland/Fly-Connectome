"""Generalization to nine unseen actuator mappings and a cheaper one-experience control."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt984_pulse as Q
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T = Q.T
K,S,L,X = T.K,T.S,T.L,T.X
ROOT = Path('artifacts/tt986_actuator_switch')
PLAN = ROOT/'protocol.json'
ROLES = ('unit','transfer','single')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(T.PLAN)
    s = _read(T.ROOT/'summary.json')
    assert s['advance']
    files = [Path(__file__),T.PLAN,T.ROOT/'summary.json',Path(Q.__file__)]
    for i in range(28,46):
        f = K.H.ROOT/f'carry-{i:02}.json.gz'
        assert _hash(f)==_read(K.H.ROOT/'audit-carry.json')['result']['files'][i]
        files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    gains = np.random.default_rng(986121226).uniform(.75,1.18,(9,5))
    _write(PLAN,dict(pins=p['pins'],indices=list(range(28,46)),roles=ROLES,
        start=_read(K.H.ROOT/'carry-28.json.gz')['start'],gains=gains.tolist(),
        method='Transfer on 18 other historical TT905 starts, with '
        'nine new random gain vectors in registration order, two '
        'assignments per vector. TT984 pulse on every serve and '
        'carried timing and competence updates through all 18. '
        'Compare unchanged, full inverse from 11 earlier pulses and '
        'one earlier nominal pulse. The last compares encoder motion '
        'at the same tick with its own earlier motion. Same command '
        'limits, public inputs and cap of three legal returns. Include '
        'all launches, reserve serves do not reset count. Report matched '
        'scores by gain as well as aggregate. This tests transfer of '
        'a command calibration skill on the same physical body.',
        decision='Look for >=8 extra returns, positive gains on at '
        'least five settings and no extra zeros vs unchanged. Prefer '
        'single if within two total of full with no more opening losses '
        'and equal or more settings improved. No tuning this cohort.'))


class One:
    def __init__(self,history):
        self.anchor = self.displacement(history[0])

    @staticmethod
    def displacement(q):
        a = np.asarray(q)
        return a[8,:5]-a[5,:5]

    def estimate(self,q):
        return np.clip(self.displacement(q)/self.anchor,.5,1.5)


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([2+slot])
    a,obs = S.M.WORLD[0]
    a.max_steps = 1000000
    role = ROLES[slot]
    model = (One if role=='single' else L.Inverse)(_read(L.ROOT/'summary.json.gz')['train'])
    deck = _read(K.H.PLAN)['deck']
    agent = Q.Calibrating()
    agent.restore(dict(rule=agent.motor.rule,state=p['start']))
    with patch.object(S.M.C.core,'draw',K.H.E.W.A.DRAW):
        for j,i in enumerate(p['indices']):
            start = process_time()
            f = path(role,i)
            initial = agent.checkpoint()
            if not f.exists():
                points = []
                left = 3
                while left:
                    card,shot = X.S.match.serve(deck,i,len(points))
                    with S.C.NEAR.local.partner.enabled([]):
                        r = T.point(agent,model,a,obs,card,shot,'unit' if slot==0 else 'transfer',
                                  p['gains'][j//2],left)
                    left -= r['legal']
                    points.append(r)
                    if r['fault']:
                        break
                _write(f,dict(protocol=_hash(PLAN),start=digest_json(initial),end=agent.checkpoint(),
                     points=points,cpu=process_time()-start,legal=3-left))
            g = _read(f)
            assert g['protocol']==_hash(PLAN) and g['start']==digest_json(initial)
            agent.restore(g['end'])
            print(role,i,g['legal'],len(g['points']),round(g['cpu'],1),flush=True)


def report():
    p = _read(PLAN)
    result = {}
    for role in ROLES:
        state = dict(rule=_read(K.H.PLAN)['rule'],state=p['start'])
        scores,files,cpu,errors = [],[],0.,[]
        for j,i in enumerate(p['indices']):
            g = _read(path(role,i))
            assert g['start']==digest_json(state) and g['protocol']==_hash(PLAN)
            state = g['end']
            files.append(_hash(path(role,i)))
            cpu += g['cpu']
            scores.append(g['legal'])
            assert g['legal']==sum(pt['legal'] for pt in g['points'])
            assert g['legal']==3 or g['points'][-1]['fault']
            gain = np.array(p['gains'][j//2])
            errors.append(abs(gain-g['points'][0]['estimate']))
            for pt in g['points']:
                rates = np.array(pt['issued'])
                expected = np.clip(rates*np.r_[gain,1.],-.8,.8)
                np.testing.assert_array_equal(expected,pt['applied'])
        groups = np.reshape(scores,(-1,2)).sum(1)
        result[role] = dict(files=files,cpu=cpu,scores=scores,total=sum(scores),groups=groups.tolist(),
                            mae=float(np.mean(errors)),zeros=scores.count(0))
        print(role,scores,groups,sum(scores),result[role]['mae'],cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),result=result))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
