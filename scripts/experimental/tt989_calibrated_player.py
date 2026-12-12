"""Public one-shot calibration interface and exact regeneration of live actions."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import so101_calibration as C,tt986_actuator_switch as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

T,K,S = M.T,M.K,M.S
ROOT = Path('artifacts/tt989_calibrated_player')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(M.PLAN)
    source = M.ROOT/'summary.json'
    s = _read(source)['result']['single']
    files = [Path(__file__),Path(C.__file__),M.PLAN,source]
    for j,i in enumerate(p['indices']):
        g = M.path('single',i)
        assert _hash(g)==s['files'][j]
        files.append(g)
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    motion = M.One(_read(T.L.ROOT/'summary.json.gz')['train']).anchor.tolist()
    checkpoint = ROOT/'checkpoint.json'
    _write(checkpoint,dict(ready=ready,player=dict(rule=_read(K.H.PLAN)['rule'],state=p['start']),motion=motion))
    files.append(checkpoint)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],indices=p['indices'],method='Verify each command, '
        'calibration estimate and outcome memory against TT986 single on all 18 '
        'historical starts using a standalone public interface. Recompute '
        'camera and use the actual encoders. The interface receives no '
        'post-mapping commands. Include every replacement serve.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    S.C.worker([4])
    a,(wide,rig,*_) = S.M.WORLD[0]
    a.max_steps = 1000000
    init = _read(ROOT/'checkpoint.json')
    agent = C.CalibratedPlayer(K.policy.OnlinePlayer(init['player']),init['motion'])
    rows = []
    start = process_time()
    with patch.object(S.M.C.core,'draw',K.H.E.W.A.DRAW):
        for i in p['indices']:
            g = _read(M.path('single',i))
            assert digest_json(agent.checkpoint()['player'])==g['start']
            for pt in g['points']:
                with S.C.NEAR.local.partner.enabled([]):
                    agent.begin_point(init['ready'])
                    a.launch(pt['shot'],card=pt['card'])
                    a.partner.reset(seed=pt['card']['seed'])
                    eye = K.R.W.A.roi.observer(rig,a.control_dt,False,wide)
                    for t,u in enumerate(pt['issued']):
                        q = a.joints.copy()
                        _,x,_,_,_ = eye.step(t,wide,q)
                        z = agent.step(x,q)
                        assert z.tolist()==u,(i,t,z,u)
                        _,_,info = T.O.advance(a,np.array(pt['applied'][t]))
                        for e in info['events']:
                            if e['kind']=='legal_return':
                                agent.on_return(e['side'])
                    if pt['fault']:
                        agent.on_arm_failure()
                    assert pt['events']==digest_json(a.events)
                    assert agent.calibration.estimate.tolist()==pt['estimate']
                    rows.append(dict(i=i,controls=t+1,events=pt['events']))
            assert agent.checkpoint()['player']==g['end']
            print(i,len(rows),sum(r['controls'] for r in rows),flush=True)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]]()
