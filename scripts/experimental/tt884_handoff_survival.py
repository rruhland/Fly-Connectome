"""Return control after a single TT883 teacher rescue and measure survival to 30."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
from copy import deepcopy
import sys
import numpy as np
from . import tt883_one_repair as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

E,T,S = B.E,B.T,B.S
J,A = E.J,T.A
ROOT = Path('artifacts/tt884_handoff_survival')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (B,E,J,J.G,J.C,T,T.O,A,S.match)]
    files += [Path(__file__),B.PLAN,B.AUDIT,E.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Apply the TT883 gate. Every TT883 teacher success starts '
        'with the memory at its actual TT872 game and the signed prefixes. '
        'Issue TT765 commands through the legal award, hold after its tape '
        'ends until award. No memory update from the teacher stroke. Return '
        'to TT859 with current encoders and optics, count legal returns up '
        'to 30 including the single rescue. Serve again after partner '
        'misses. Store every action, credit and event on each changed point. '
        'Historical oracle diagnosis only, no learner streak credit.'))


def path(i):
    return ROOT/f'play-{i:02}.json.gz'


def play(m,mem,card,shot,count,lesson,old):
    a,(wide,rig,stride,lo,hi) = S.M.WORLD[0]
    a.launch(shot,card=card)
    a.partner.reset(seed=card['seed'])
    eye = A.roi.observer(rig,a.control_dt,False,wide)
    ref = np.array(_read(S.C.NEAR.source.PLAN)['ready'])
    actor = J.G.Player(m,mem)
    tally = S.match.PointCounter(count)
    start = mem.state()
    hand = None
    if lesson:
        onset = lesson['onset']
        hand = onset+lesson['replay']['ticks']
        tape = lesson['tape']
    actions = []
    for t in range(a.max_steps):
        q = a.joints.copy()
        _,x,_,_,_ = eye.step(t,wide,q)
        u = actor.command(x,q,ref,stride,lo,hi)
        if lesson and t<onset:
            assert u.tolist()==old['actions'][t]
        if lesson and onset<=t<hand:
            if t==onset:
                assert actor.windows[-1]['memory']==old['windows'][-1]['memory']
                assert actor.windows[-1]['ticks'][0]==lesson['history'][14]
                before = mem.state()
            assert actor.active['start']==onset
            actor.active['choice'] = None
            u = np.array(tape[t-onset]) if t-onset<len(tape) else np.zeros(6)
        end,cap,info = T.O.advance(a,u)
        assert not cap
        actions.append(u.tolist())
        ref = np.clip(ref+stride*u,lo,hi)
        actor.hear([int(e['side']) for e in info['events'] if e['kind']=='legal_return'])
        tally.observe(info['events'])
        if t+1==hand:
            assert digest_json(a.events)==lesson['replay']['events']
            assert tally.count==lesson['case']['before']+1
            assert mem.state()==before and actor.updates[-1]['legal'] and actor.active is None
            assert actor.updates[-1]['eligibility'] is None
        if end or tally.count>=30:
            break
    assert not lesson or len(actions)>=hand
    reason = 'reached' if tally.count==30 else tally.finish()['reason']
    if reason=='arm_fault' and actor.waiting:
        actor.award(False)
    outcomes = [o['reward'] for o in T.O.rally_outcomes(a.events) if o['reward'] is not None]
    assert outcomes==[float(c['legal']) for c in actor.updates]
    assert count+sum(outcomes)==tally.count
    return dict(card=card,shot=shot,start=start,end=mem.state(),opening_count=count,closing_count=tally.count,
        actions=actions,credit=actor.updates,events=deepcopy(a.events),placements=deepcopy(a.point_placements()),
        windows=actor.windows,reason=reason,hand=hand)


def trial(m,r):
    c = r['case']
    deck = _read(E.PLAN)['deck']
    g = _read(Path(c['origin']))
    i,j = c['parent'],c['point']
    mem = E.memory('carry',g['start'])
    if j:
        mem,_ = E.verify(dict(points=g['points'][:j]),m,mem,True)
    old = g['points'][j]
    count,points = old['opening_count'],[]
    while True:
        k = j+len(points)
        card,shot = S.match.serve(deck,i,k)
        with patch.object(S.M.C.core,'draw',A.DRAW),S.C.NEAR.local.partner.enabled([]):
            pt = play(m,mem,card,shot,count,r if k==j else None,old)
        count = pt['closing_count']
        points.append(pt)
        if pt['reason'] in ('arm_fault','reached'):
            break
    return dict(parent=i,points=points,end=mem.state(),before=g['returns'],after=count,follow=count-g['returns']-1)


def check():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    a = _read(B.ROOT/'repairs.json')
    assert a['protocol']==_hash(B.PLAN)
    assert all(_hash(B.path(i))==v for i,v in enumerate(a['files']))
    return a


def run(slot):
    a = check()
    S.C.worker([slot])
    S.M.WORLD[0][0].max_steps = 1000000
    m = E.motor('carry')
    with E.context('carry'):
        for i in a['hits'][[0,2,3].index(slot)::3]:
            f = path(i)
            if f.exists():
                assert _read(f)['protocol']==_hash(PLAN)
                continue
            start = process_time()
            z = trial(m,_read(B.path(i)))
            E.write(f,dict(protocol=_hash(PLAN),lesson=a['files'][i],i=i,cpu=process_time()-start,**z))
            print(i,z['parent'],z['before'],z['after'],flush=True)


def report():
    a = check()
    rows = []
    for i in a['hits']:
        z = _read(path(i))
        assert z['protocol']==_hash(PLAN) and z['lesson']==a['files'][i]
        lesson = _read(B.path(i))
        old = _read(Path(lesson['case']['origin']))
        count = old['points'][-1]['opening_count']
        state = z['points'][0]['start']
        for pt in z['points']:
            assert pt['start']==state and pt['opening_count']==count
            tally = S.match.PointCounter(count)
            tally.observe(pt['events'])
            assert tally.count==pt['closing_count']
            count,state = tally.count,pt['end']
            if count<30:
                assert tally.finish()['reason']==pt['reason']
        assert count==z['after'] and state==z['end'] and count>z['before']
        rows.append(dict(i=i,file=_hash(path(i)),**{k:z[k] for k in ('before','after','follow','cpu','parent')}))
    reached = sum(r['after']==30 for r in rows)
    ok = len(rows)>=7 and bool(a['openings']) and reached>=4
    print(len(rows),reached,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),repairs=_hash(B.ROOT/'repairs.json'),rows=rows,
        reached=reached,short=sum(r['follow']<2 for r in rows),sufficient=sum(r['before']==29 for r in rows),
        cpu=sum(r['cpu'] for r in rows),advance=ok))


if __name__=='__main__':
    arg = sys.argv[1]
    globals()[arg]() if arg in ('design','report') else run(int(arg))
