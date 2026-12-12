"""Training-only full physics probe for four missed low openings."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import tt40_low_feasibility as P, tt844_stroke_discovery as V, tt850_mixed_consensus as M
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

S,O,A = V.S,V.O,V.A
ROOT = Path('artifacts/tt855_opening_authority')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (P,S,O,A,M,M.M,V)]
    files += [Path(__file__),V.PLAN,V.ROOT/'summary.json',M.PLAN,M.J.PLAN,
              Path(P.__file__).with_name('tt29_rally_physics.py')]
    cases = []
    for f in (M.J.ROOT/'carry-06.json.gz',M.J.ROOT/'carry-08.json.gz',
              M.path(0,1,'trio'),M.path(0,4,'trio')):
        files.append(f)
        g = _read(f)
        assert g['complete'] and not g['returns']
        p = g['points'][-1]
        assert len(p['credit'])==1 and p['reason']=='arm_fault'
        cases.append(dict(origin=str(f),point=len(g['points'])-1,leg=0,id=p['card']['id'],
            t=p['windows'][0]['t']-8,arrival=A.receipts.arrival(p['events'],p['placements']['delivered'][0])))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        cases=cases,method='Both TT844 unresolved openings and first two '
        'TT850 TT614 trio opening faults observed while mixed blocks run. '
        'Offline privileged planning diagnosis using TT40 signed inverse '
        'from simulated contact and flight. Start eight controls before '
        'onset, 96 candidates by four rounds. Preserve robot, native '
        'opponent, shot and prefix. Independent native reissue of each '
        'shortlisted rate tape, clamping the sixth axis to zero. Only '
        'signed commands, public observations and actual awards eligible '
        'for later training. No deployed learner, never streak credit.',
        gate='Require native verified legal suffix on at least one TT844 '
        'unresolved case and one TT850 case for studying this teacher '
        'as a source of early demonstrations. Characterize remaining '
        'misses. No censoring or claims of physical impossibility.'))


def trial(c,i):
    p = _read(Path(c['origin']))['points'][c['point']]
    t = c['t']
    a = S.M.WORLD[0][0]
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    for u in p['actions'][:t]:
        end,cap,_ = O.advance(a,u)
        assert not end and not cap
    assert a.joints.tolist()==p['windows'][0]['pre'][-8]['q']
    state = O.save(a)
    old = O.branch(c,state,np.array(p['actions'][t:]))
    assert not old['legal']
    O.load(a,state)
    teacher = P.TapeProbe(a,steering=True)
    selected,record = teacher.search(85500+i,96,4,p,t,0)
    moves = []
    for v in selected:
        u = np.array(v['suffix'])
        u[:,5] = 0.
        outcome = O.branch(c,state,u)
        assert outcome==O.branch(c,state,u)
        moves.append(dict(tape=u.tolist(),actual=outcome))
    return dict(prefix=digest_json(p['actions'][:t]),case=c,original=old,training=record,moves=moves)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    S.C.worker([1])
    S.M.WORLD[0][0].max_steps = 1000000
    wins,files,cpu = [],{},0.
    for i,c in enumerate(p['cases']):
        f = ROOT/f'probe-{i:02}.json.gz'
        if not f.exists():
            t = process_time()
            with S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',A.DRAW):
                r = trial(c,i)
            _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-t,**r))
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==c
        files[f.name] = _hash(f)
        cpu += z['cpu']
        wins.append(sum(r['actual']['legal'] for r in z['moves']))
        print(c['id'],wins[-1],[v['contacts'] for v in z['training']['rounds']],z['cpu'],flush=True)
    ok = bool(any(wins[:2]) and any(wins[2:]))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),wins=wins,files=files,advance=ok,cpu=cpu))


if __name__=='__main__':
    globals()[sys.argv[1]]()
