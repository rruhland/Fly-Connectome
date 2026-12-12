"""Test actuator transfer during live play and a return to nominal response."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt983_actuator_reuse as L,tt783_cross_roster as X
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

K,S,O = L.K,L.S,L.O
ROOT = Path('artifacts/tt984_actuator_play')
PLAN = ROOT/'protocol.json'
ROLES = ('unit','transfer','immediate')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(L.PLAN)
    f = L.ROOT/'summary.json.gz'
    s = _read(f)
    assert s['protocol']==_hash(L.PLAN) and s['advance']
    files = [Path(__file__),Path(X.S.match.__file__),L.PLAN,f]
    start = K.H.ROOT/'carry-12.json.gz'
    for i in range(12,27):
        g = K.H.ROOT/f'carry-{i:02}.json.gz'
        assert _hash(g)==_read(K.H.ROOT/'audit-carry.json')['result']['files'][i]
        files.append(g)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],roles=ROLES,start=_read(start)['start'],
        indices=list(range(12,27)),gain=p['gains'][0],
        method='Three online TT937 players each continuing from TT905 '
        'carry-12 start. Twelve historical assignments with the first '
        'TT983 gain change followed by three back under the original '
        'response. During 18 control intervals at the start of each '
        'serve, make the same small calibration pulse and read the '
        'encoders. Compare no compensation, instantaneous displacement '
        'and the TT983 stored movement inverse. Keep the estimate '
        'within each point. No applied commands or real scaling enter '
        'the controller. Each players internal reference integrates '
        'its own estimate of the effective command. Issued rates and '
        'effective rates both limited to 0.8. Use live camera, motor '
        'and timing/skill learning after every award. Count until '
        'the third legal return or actual failure. Same partner and '
        'reserve serves. Record all command paths. Capped diagnostics '
        'only. Compare nominal performance after return to the original '
        'interface with the unit controller. No independent qualification.',
        gate='For a useful first transfer require >=5 extra legal '
        'over unit and immediate on the 12 changed starts, fewer '
        'opening misses than unit and no fewer total on nominal '
        'than unit. If all struggle, measure saturation costs.'))


def point(agent,model,a,obs,card,shot,role,hardware,needed):
    wide,rig,stride,lo,hi = obs
    agent.begin_point()
    a.launch(shot,card=card)
    a.partner.reset(seed=card['seed'])
    eye = K.R.W.A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    history,issued,applied,labels = [],[],[],[]
    est = np.ones(5)
    count = 0
    for t in range(20000):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        u = agent.step(x,q,ref)
        if t<=L.TICKS:
            history.append(q.tolist())
        if t==L.TICKS:
            if role=='transfer':
                est = model.estimate(history)
            elif role=='immediate':
                est = L.immediate(np.array(history),stride)
        if t<L.TICKS:
            assert not np.any(u)
            command = L.pulse(t)
        else:
            command = L.apply(u,1/est)
        issued.append(command.tolist())
        effective = L.apply(command,hardware)
        applied.append(effective.tolist())
        end,cap,info = O.advance(a,effective)
        assert not cap
        ref = np.clip(ref+stride*L.apply(command,est),lo,hi)
        for e in info['events']:
            if e['kind']!='legal_return':
                continue
            side = int(e['side'])
            legal = agent.waiting and side==1
            note = agent.on_return(side)
            if legal:
                count += 1
                labels.append([True,note])
        if end or count==needed:
            break
    else:
        raise RuntimeError('no physical end')
    fault = end and agent.waiting
    if fault:
        labels.append([False,agent.on_arm_failure()])
    assert sum(z[0] for z in labels)==count
    return dict(shot=shot,card=card,issued=issued,applied=applied,history=history,estimate=est.tolist(),
          credit=labels,events=digest_json(a.events),legal=count,fault=bool(fault),ended=bool(end))


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([slot])
    a,obs = S.M.WORLD[0]
    a.max_steps = 1000000
    model = L.Inverse(_read(L.ROOT/'summary.json.gz')['train'])
    deck = _read(K.H.PLAN)['deck']
    agent = K.policy.OnlinePlayer()
    agent.restore(dict(rule=agent.motor.rule,state=p['start']))
    role = ROLES[slot]
    with patch.object(S.M.C.core,'draw',K.H.E.W.A.DRAW):
        for i in p['indices']:
            start = process_time()
            f = path(role,i)
            initial = agent.checkpoint()
            if f.exists():
                g = _read(f)
                assert g['protocol']==_hash(PLAN) and g['start']==initial
                agent.restore(g['end'])
                continue
            points = []
            left = 3
            while left:
                card,shot = X.S.match.serve(deck,i,len(points))
                with S.C.NEAR.local.partner.enabled([]):
                    r = point(agent,model,a,obs,card,shot,role,p['gain'] if i<24 else np.ones(5),left)
                left -= r['legal']
                points.append(r)
                if r['fault']:
                    break
            _write(f,dict(protocol=_hash(PLAN),start=initial,end=agent.checkpoint(),points=points,
                          cpu=process_time()-start,legal=3-left))
            print(role,i,3-left,len(points),round(process_time()-start,1),flush=True)


def report():
    p = _read(PLAN)
    result = {}
    for role in ROLES:
        state = p['start']
        scores,files,cpu = [],[],0.
        for i in p['indices']:
            f = path(role,i)
            g = _read(f)
            assert g['protocol']==_hash(PLAN) and g['start']['state']==state
            state = g['end']['state']
            files.append(_hash(f))
            cpu += g['cpu']
            scores.append(g['legal'])
            assert g['legal']==sum(pt['legal'] for pt in g['points'])
            assert g['legal']==3 or g['points'][-1]['fault']
            for pt in g['points']:
                rates = np.array(pt['issued'])
                expected = np.clip(rates[:,:5]*(p['gain'] if i<24 else 1.),-.8,.8)
                np.testing.assert_array_equal(expected,np.array(pt['applied'])[:,:5])
        result[role] = dict(files=files,cpu=cpu,scores=scores,changed=sum(scores[:12]),
                            nominal=sum(scores[12:]),zeros=scores[:12].count(0))
        print(role,scores,result[role]['changed'],cpu)
    a,b,c = [result[r] for r in ROLES]
    ok = b['changed']>=5+max(a['changed'],c['changed']) and b['zeros']<a['zeros'] and b['nominal']>=a['nominal']
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),result=result,advance=ok))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
