"""Historical counterfactuals on the eight actual TT1126 terminal offers."""
from argparse import ArgumentParser
from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1126_wrist_fresh as F
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

L, C, P, O = F.L, F.C, F.P, F.C.O
ROOT = Path('artifacts/tt1160_wrist_faults')
PLAN = ROOT/'protocol.json'
OFFSETS = ('early',0,5,10)
ROLES = ('fixed','grade')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), Path(P.__file__), Path(P.R.__file__), Path(L.player.__file__),
             Path(O.__file__), F.PLAN,F.ROOT/'summary.json', P.FIT,C.START,C.OPTIC,L.player.DEFAULT,
             *(F.path(i) for i in range(8))]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        roles=ROLES,offsets=OFFSETS,method='Retrospective diagnosis of all eight TT1126 faults. '
        'Replay the native wrist-only player and all prior live updates from its corresponding '
        'pre-game checkpoint. Require every command, frame hash, event and endpoint. '
        'Evaluate disposable branches replacing only the six optical inputs from the sixth '
        'control after the last far contact, from the original public wrist cue, or from '
        'five or ten controls after that cue. Use live fixed stereo with a local warmup '
        'and, separately, an evaluator-only exact-position and velocity diagnostic. '
        'Never update from a branch, never feed grade-only values into the learner. '
        'After visible departure or 26 controls of active motion hold the last commanded '
        'reference. Native one-return scoring only, no streaks, no fresh starts. '
        'Compare exact incoming fingerprints and reissue every rescue.'))


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def vector(x):
    return None if x is None else x.tolist()


def grade(a):
    """Evaluator-only diagnostic vector. Never used in prefix replay or training."""
    return np.r_[a.ball,a.velocity]


def actor_copy(actor):
    # The large fitted banks are read-only. The policy tracks the current side.
    motor = copy(actor.motor)
    motor.policy = copy(actor.motor.policy)
    return deepcopy(actor,{id(actor.motor):motor})


def snapshot(a,agent,eye,t,ref):
    assert agent.move is None
    return (O.save(a),actor_copy(agent),deepcopy(eye),t,ref.copy())


def stereo(sensor,t,q,wide):
    return C.eye.observed(sensor,t,wide.capture() if not t%2 else None,q)


def arrival(a):
    return O.A.receipts.arrival(a.events,a.point_placements()['delivered'][-1])


def prefix(env,game,agent,previous):
    """Actual public wrist path. Fixed stereo runs in shadow near the final delivery."""
    a,_,wide,rig,nominal,(stride,lo,hi) = env
    pt, = game['points']
    agent.restore(previous)
    agent.begin_point()
    card = pt['card']
    a.launch(pt['shot'],card=card)
    a.partner.reset(seed=card['seed'])
    ref = np.array(_read(C.S.C.NEAR.source.PLAN)['ready'])
    observer = P.WristPhase(nominal,C.eye.Registration(_read(C.START)))
    fixed = L.begin('fixed',rig,None,None)
    far = max(e['step'] for e in pt['events'] if e['kind']=='contact' and e['side']==-1)
    early = far+6
    rgb = sha256()
    cuts, data = {},{}
    cue = None
    for t,u in enumerate(pt['actions']):
        q = a.joints.copy()
        im = None if t%2 else a.render_wrist()
        if im is not None:
            rgb.update(im.tobytes())
        x = observer.step(t,im,q)
        if t==early:
            cuts['early'] = snapshot(a,agent,fixed,t,ref)
        if (t>=early and cue is None and x is not None and x[4]<-.9 and -.49>x[1]>-1.62
                and x[2]>.77 and agent.phase.prior.tick>=agent.phase.prior.next):
            cue = t
            cuts[0] = snapshot(a,agent,fixed,t,ref)
        if far-14<=t and (cue is None or t<=cue+10):
            both = stereo(fixed,t,q,wide)
            data[t] = dict(wrist=vector(x),fixed=vector(both),grade=vector(grade(a)))
        actual = agent.step(x,q,ref)
        assert actual.tolist()==u,(game['index'],t)
        if t==cue:
            assert agent.move is not None and agent.age==1
        end,cap,info = O.advance(a,actual)
        assert not cap
        ref = np.clip(ref+stride*actual,lo,hi)
        for e in info['events']:
            if e['kind']=='legal_return':
                agent.on_return(int(e['side']))
    assert end and cue is not None and rgb.hexdigest()==pt['rgb']
    assert digest_json(a.events)==digest_json(pt['events'])
    agent.on_arm_failure()
    assert agent.checkpoint()==game['end']
    return cuts,data,dict(cue=cue,early=early,far=far,arrival=arrival(a),rgb=pt['rgb'],
                          commands=len(pt['actions']),events=digest_json(a.events))


def play(env,cut,role,offset,original,data,meta):
    a,_,wide,_,_,(stride,lo,hi) = env
    state,source,shadow,start,ref = cut
    O.load(a,state)
    agent = actor_copy(source)
    fixed = deepcopy(shadow) if role=='fixed' else None
    begin = start if offset=='early' else start+offset
    cue = None
    tape = []
    for t in range(start,start+160):
        if cue is None or t<cue+26:
            q = a.joints.copy()
            if role=='fixed':
                x = stereo(fixed,t,q,wide)
            elif role=='grade':
                x = grade(a)
            else:
                raise ValueError(role)
            if t<begin:
                x = data[t]['wrist']
            u = agent.step(x,q,ref)
            if t<begin:
                assert u.tolist()==original['actions'][t]
            if cue is None and agent.move is not None:
                cue = t
            if agent.departed:
                u = np.zeros(6)
        else:
            u = np.zeros(6)
        tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    # No branch result goes into any memory. Check even the disposable copy.
    assert agent.memory.state()==source.memory.state()
    result = O.rally_outcomes(a.events)[-1]
    assert result['reward'] is not None
    hit = a.point_placements()['delivered'][-1]['near_contact']
    measured = arrival(a)
    changing = next((k+start for k,u in enumerate(tape)
                     if k+start>=len(original['actions']) or u!=original['actions'][k+start]),None)
    answer = dict(legal=bool(result['legal']),same=measured==meta['arrival'],arrival=measured,
                  cue=cue,start=start,switch=begin,first_change=changing,tape=tape,
                  hit=None if hit is None else hit['step'],events=digest_json(a.events))
    if answer['legal']:
        outcome = O.branch(dict(leg=original['offers']-1,arrival=measured),state,np.array(tape))
        assert outcome['legal'] and outcome['events']==answer['events'] and outcome['ticks']==len(tape)
        answer['replay'] = outcome
    return answer


def run(core,agent=None):
    plan = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in plan['pins'].items())
    start = process_time()
    if agent is None:
        agent = L.player.OnlinePlayer()
    with C.world(core) as env:
        for i,game in enumerate(F.completed()):
            if path(i).exists():
                assert _read(path(i))['protocol']==_hash(PLAN)
                continue
            before = process_time()
            previous = _read(L.player.DEFAULT) if not i else _read(F.path(i-1))['end']
            with C.S.C.NEAR.local.partner.enabled([]):
                cuts,data,meta = prefix(env,game,agent,previous)
                cost = process_time()-before
                print(i,'prefix',cost,meta['cue'],meta['early'],flush=True)
                arms = {}
                for role in ROLES:
                    arms[role] = {}
                    for offset in OFFSETS:
                        cut = cuts['early' if offset=='early' else 0]
                        trial = play(env,cut,role,offset,game['points'][0],data,meta)
                        arms[role][str(offset)] = trial
                assert agent.checkpoint()==game['end']
            _write(path(i),dict(protocol=_hash(PLAN),index=i,measurements=data,meta=meta,
                                arms=arms,prefix_cpu=cost,cpu=process_time()-before))
            print(i,[[int(r['legal']) for r in v.values()] for v in arms.values()],
                  round(process_time()-start,1),flush=True)
    report()


def report():
    rows = [_read(path(i)) for i in range(8)]
    assert all(r['protocol']==_hash(PLAN) for r in rows)
    stats = {}
    for role in ROLES:
        stats[role] = {}
        for offset in OFFSETS:
            trials = [r['arms'][role][str(offset)] for r in rows]
            stats[role][str(offset)] = dict(
                repaired=[i for i,r in enumerate(trials) if r['legal'] and r['same']],
                mismatch=[i for i,r in enumerate(trials) if not r['same']])
    result = dict(protocol=_hash(PLAN),stats=stats,cpu=sum(r['cpu'] for r in rows),
                  files=[_hash(path(i)) for i in range(8)])
    print(result,flush=True)
    _write(ROOT/'summary.json',result)


if __name__=='__main__':
    arg = ArgumentParser()
    arg.add_argument('action',choices=('design','run','report'))
    arg.add_argument('--core',type=int,default=4)
    args = arg.parse_args()
    run(args.core) if args.action=='run' else globals()[args.action]()
