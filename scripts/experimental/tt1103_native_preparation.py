"""Verify the frozen preparation in live camera branches of historical TT817 shots."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1102_preparation_observer as P, tt1049_live_preparation as L
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

A,O,S,Y = L.A,L.O,L.S,P.Y
ROOT = Path('artifacts/tt1103_native_preparation')
PLAN = ROOT/'protocol.json'
ROSTERS = [('TT969','tt969_mixed_offset','prior'),('TT957','tt957_mixed_practice','early'),
           ('TT994','tt994_mixed_reflex','prior')]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(P.ROOT/'summary.json')
    assert s['advance'] and s['policy']==_hash(P.POLICY)
    files = [Path(__file__),Path(P.__file__),Path(L.__file__),Path(P.T.__file__),Path(P.E.__file__),
             Path(Y.__file__),Path(Y.J.G.__file__),Path(O.__file__),P.PLAN,P.ROOT/'summary.json',P.POLICY]
    rows,seen = [],set()
    for label,directory,name in ROSTERS:
        group = set()
        base = ROOT.parent/directory
        summary = base/f'{name}.json'
        files.append(summary)
        for i,h in enumerate(_read(summary)['files']):
            f = base/f'{name}-{i:02}.json.gz'
            files.append(f)
            assert _hash(f)==h
            for j,pt in enumerate(_read(f)['points']):
                idx = pt['card']['id']
                group.add(idx)
                for k,w in enumerate(pt['windows']):
                    if P.E.target(w['ticks'][6]['x']):
                        rows.append(dict(label=label,file=str(f),j=j,k=k,launch=idx))
        assert not seen&group
        seen.update(group)
    _write(PLAN,dict(rows=rows,pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='After freezing the TT1102 readout, replay every archived onset '
        'satisfying the TT1100 fast-right optical test. Reconstruct TT934 camera, '
        'movement commands and historical memory through the intervention. Enable '
        'the edit only on the audited response, with all later camera and feedback '
        'updates computed online. Check command replay and event digest via TT652. '
        'Practice TT969 has eight optical cases, TT957 and TT994 prior have two '
        'each. No selection by award or by correction. No full-game score claim.',
        gate='Require >=3 net saves on the matched training cases, at least 2 on '
        'transfer, no new losses and physical verification of each for a larger trial.'))
    print(rows,flush=True)


def live(a,m,case):
    game = _read(Path(case['file']))
    pt = game['points'][case['j']]
    k = case['k']
    w = pt['windows'][k]
    mem = Y.G.Memory('carry',game['start'])
    for b in game['points'][:case['j']]:
        for c in b['credit']:
            mem.update(c['eligibility'],c['legal'])
    player = Y.Player(m,mem)
    wide,rig,stride,lo,hi = S.M.WORLD[0][1]
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    history,tape = [],[]
    for tick in range(w['t']+170):
        j = tick-w['t']
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(tick,wide,q)
        if j==0:
            assert player.active is None and list(player.history)==w['pre']
            if 'risk' not in game['start']:
                assert digest_json(mem.state())==w['memory']
            before = O.save(a)
            with patch.object(Y.J.G,'Movement',P.Select):
                u = player.command(x,q,ref,stride,lo,hi)
            motion = player.active['motion']
            assert isinstance(motion,P.Select)
        else:
            u = player.command(x,q,ref,stride,lo,hi)
        if j<6:
            assert u.tolist()==pt['actions'][tick],(j,tick)
        if j>=0:
            packet = dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist())
            if j<=6:
                assert packet==w['ticks'][j]
            history.append(packet)
            tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        sides = [int(e['side']) for e in info['events'] if e['kind']=='legal_return']
        player.hear(sides)
        if end or (j>=0 and 1 in sides):
            break
    offer = O.rally_outcomes(a.events)[k]
    assert offer['reward'] is not None and len(tape)>6
    receipt = A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    verified = O.branch(dict(leg=k,arrival=receipt),before,np.asarray(tape))
    assert (verified['legal'],verified['ticks'],verified['events'])==(offer['legal'],len(tape),digest_json(a.events))
    original = pt['actions'][w['t']:w['t']+len(tape)]
    difference = next((j for j,(a,b) in enumerate(zip(original,tape)) if a!=b),None)
    active = motion.preparation is not None
    if difference is not None:
        assert active and difference>=6
    return dict(original=pt['credit'][k]['legal'],active=active,changed=difference,
                verified=verified,history=history,tape=tape,delta=motion.delta.tolist())


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run():
    cfg = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in cfg['pins'].items())
    a = P.E.X.F._world(0)
    m = Y.motor('early')
    m.preparation = _read(P.POLICY)
    rows = []
    for i,case in enumerate(cfg['rows']):
        f = path(i)
        if not f.exists():
            begin = process_time()
            with Y.course(a),S.C.NEAR.local.partner.enabled([]):
                r = live(a,m,case)
            _write(f,dict(protocol=_hash(PLAN),case=case,cpu=process_time()-begin,**r))
        z = _read(f)
        assert z['case']==case and z['protocol']==_hash(PLAN)
        assert digest_json(z['tape'])==z['verified']['commands']
        row = dict(**case,original=z['original'],new=z['verified']['legal'],active=z['active'],
                   changed=z['changed'],file_hash=_hash(f),cpu=z['cpu'])
        print(i,row['label'],row['original'],row['new'],row['changed'],round(row['cpu'],2),flush=True)
        rows.append(row)
    gain = [sum(r['label']==label and r['new'] and not r['original'] for r in rows)
            for label,_,_ in ROSTERS]
    loss = [sum(r['label']==label and r['original'] and not r['new'] for r in rows)
            for label,_,_ in ROSTERS]
    ok = gain[0]>=3 and sum(gain[1:])>=2 and sum(loss)==0
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,gain=gain,loss=loss,
                                    cpu=sum(r['cpu'] for r in rows),advance=ok))
    print(gain,loss,ok)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
