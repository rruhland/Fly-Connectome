"""CL255. Reconstruct all opening and rally decisions against independent replay."""
from pathlib import Path
import sys
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from . import serve_games as live
from .serve_games import ROLES,Deck,ROOT,PLAN,witness,stream,run,motor,digest,_read,_write
from .arrival_audit import base,delivery


def audit(point,z,tracker,role,F,bank,limits):
    if not point['windows']:
        return witness.audit(point,z,tracker,role,F,bank,limits)
    first = point['windows'][0]
    packets = first['opening_packets']
    assert first['t']==len(packets)
    assert packets[-len(first['pre']):]==[h['x'] for h in first['pre']]
    gate = tracker.gate
    gate.reset()
    cue = None
    for t,x in enumerate(packets):
        q,ref = z[t,9:14],z[t,14:19]
        command = gate.command(x,q,ref)
        if cue is None and gate.neighbor is not None:
            cue = t
        if command is not None:
            np.testing.assert_allclose(command,point['actions'][t],rtol=0.,atol=1.e-10)
    start = gate.onset()
    first_call = True
    def movement(*args):
        nonlocal first_call
        if first_call:
            first_call = False
            if start is not None:
                return start
        return F.gesture(*args)
    choices,n,leads = witness.audit(point,z,tracker,role,SimpleNamespace(gesture=movement),bank,limits)
    assert not first_call
    if start is not None:
        assert first['t']-cue==gate.count
        tracker.used[tracker.slot] += 1
        choices[0] = -tracker.used[tracker.slot]
        n += gate.count
    tracker.openings.append(dict(game=tracker.game,point=point['point_index'],launch=point['card']['id'],
                    cue=cue,onset=first['t'],neighbor=gate.neighbor,changed=start is not None,
                    source=gate.source,legal=point['credit'][0]['legal']))
    return choices,n,leads


def group(role,slots,files):
    from scripts.experimental import tt2054_live_policy as F
    limit = base.old.base.deck.live_wing.w.m.cap.DATA
    files.update([F.BANK,limit])
    tracker = witness.Witness(0,role)
    tracker.gate = stream.Gate(role=='nearest')
    tracker.openings = []
    tracker.used = [0]*slots
    for slot in range(slots):
        files.add(run.folder(0,slot,role)/'observer.npz')
    with np.load(F.BANK) as f,np.load(limit) as l:
        bank,limits = dict(f),l['limits']
    # The existing grouping loop is over four files of four games. For the
    # preregistered pilot, check only the first file and all four games in it.
    with run.context(0,role),patch.object(base.pilot,'audit',audit),\
        patch.object(base.pilot,'range',lambda n:range(slots) if n==4 else range(n),create=True):
        games,checks = base.pilot.group(role,files,tracker,F,bank,limits)
    tracker.checkpoint()
    assert tracker.game==4*slots-1 and tracker.slot==slots-1 and len(games)==4*slots
    checks.pop('high')
    checks.update(witness.summary(tracker.rows),records=tracker.rows,openings=tracker.openings)
    return games,checks


def pair(left,right):
    changes = []
    for a,b in zip(left,right,strict=True):
        assert a['card']==b['card'] and a['shot']==b['shot']
        diff = next((j for j,(u,v) in enumerate(zip(a['actions'],b['actions'])) if u!=v),None)
        if diff is None:
            assert a['actions']==b['actions'] and a['credit']==b['credit']
            continue
        x,y = a['windows'][0],b['windows'][0]
        assert diff<min(x['t'],y['t'])
        assert x['opening_packets'][:diff+1]==y['opening_packets'][:diff+1]
        changes.append((a['card']['id'],diff))
        break
    if not changes:
        assert len(left)==len(right)
    return changes


def report(slots):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1188_switch_witness as replay,tt1730_approach_history as opt
    start = process_time()
    files = {Path(__file__),PLAN,Deck.DECK,motor.BANK,stream.BANK,run.baseline.BANK}
    files.update(Path(x.__file__) for x in (live,stream,run,witness,base,base.old.audit,base.pilot,delivery,
                                             run.trace.replay,replay,opt))
    allocation = _read(Deck.DECK)
    assert all(digest(k)==v for k,v in allocation['pins'].items())
    Deck(0).validate(allocation['deck'])
    games,checks,players,breadth = {},{},{},{}
    with live.setup():
        for k in ROLES:
            g,c = group(k,slots,files)
            games[k],checks[k] = g,c
            players[k] = base.old.audit.summarize(g)
            players[k].pop('by_twist')
            b = base.breadth(g,opt.flight)
            deliveries = [d for game in g for d in delivery.game(game,opt.flight)]
            b['verified'] = delivery.summary(deliveries,players[k]['scores'])
            assert players[k]['replies'][0]==len(deliveries)==b['n']==c['earned']
            breadth[k] = b
    rows = []
    for i,(a,b) in enumerate(zip(games['stock'],games['nearest'],strict=True)):
        changes = pair(a['points'],b['points'])
        ids = [next(r for r in checks[k]['openings'] if r['game']==i) for k in ROLES]
        x,y = ids
        assert (x['launch'],x['cue'],x['neighbor'])==(y['launch'],y['cue'],y['neighbor'])
        assert not x['changed']
        changed = [v for v in checks['nearest']['openings'] if v['game']==i and v['changed']]
        if changes:
            assert changed and changes[0][0]==changed[0]['launch'] and changes[0][1]>=changed[0]['cue']
        else:
            assert not changed and a['returns']==b['returns']
        rows.append(dict(launch=x['launch'],first_change=changes,legal=[x['legal'],y['legal']],
                         delta=b['returns']-a['returns'],rescued=a['returns']==0<b['returns'],
                         displaced=b['returns']==0<a['returns']))
    a,b = [players[k] for k in ROLES]
    delta = [r['delta'] for r in rows]
    passed = (any(r['rescued'] for r in rows) and not any(r['displaced'] for r in rows)
              and b['total']>=a['total'] and b['median']>=a['median']
              and b['replies'][0]>=.99*b['replies'][1]>0)
    return dict(players=players,checks=checks,breadth=breadth,rows=rows,advance=passed,
                margin=sum(delta)-max([0]+delta),repeat=b['scores'][:4].count(0)<3,
                cpu=sum(c['cpu']+c['replay'] for c in checks.values())+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    slots = int(sys.argv[1])
    assert slots in (1,4)
    d = report(slots)
    _write(ROOT/('pilot.json' if slots==1 else 'results.json'),d)
    for k,v in d['players'].items():
        print(k,v['scores'],v['total'],v['zeros'],v['median'],v['replies'])
    print(d['repeat'],d['advance'],d['margin'],d['cpu'],[r for r in d['rows'] if r['first_change']])
