"""Complete one historical game from its prior memory using the frozen slow correction."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import tt1242_rate_inverse as rate, tt1188_switch_witness as audit
from .tt4_transfer_trial import _hash, _read, _write

N,G = audit.N,audit.G
T = N.T
early = rate.early
ROOT = Path('artifacts/tt1243_early_game')
PLAN = ROOT/'protocol.json'
INDEX = 5
BASE = N.ROOT/f'prior-{INDEX:02}.json.gz'
GAME = ROOT/'game.json.gz'
WEIGHTS = early.ROOT/'summary.json'


def design():
    report = rate.ROOT/'summary.json'
    changed, = [r for r in _read(report)['rows'] if r['legal'][-1]!=r['legal'][0]]
    target=_read(WEIGHTS)['rows'][changed['i']]
    assert target['file']==str(BASE)
    files = [Path(__file__),rate.PLAN,Path(rate.__file__),Path(early.__file__),Path(audit.__file__),
             Path(N.__file__),Path(N.S.__file__),Path(T.__file__),Path(G.H.__file__),N.PLAN,
             BASE,WEIGHTS,report,rate.ROOT/f"case-{changed['i']:03}.json.gz"]
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        index=INDEX,matched=changed['i'],method='TT1187 game five, chosen because TT1242 saved '
        'one of its arrivals. Use the same starting memory and launch roster. Run the unmodified '
        'TT1187 player with the fixed TT1240 slow alert and TT1242 full rate correction on any '
        'eligible preparation. Use current camera, previous and current encoders, controller '
        'references, learned weights and motor only. Retain live optical stopping, memory, '
        'recovery and the real reacting partner. Continue over opponent errors through arm failure. '
        'Reconstruct all decisions from public history, verify changed command and first arrival. '
        'Independently replay the signed commands on a new court and compare every event, '
        'placement, score and contact owner. Selected historical witness only. No new roster.'))


def policy(weights, threshold, arm, log):
    """A slow controller built only from the fixed model and the earlier optical fit."""
    class Center(G.H.Slow):
        inspected = False

        def command(self,j,x,q,prev,ref,limits):
            u=super().command(j,x,q,prev,ref,limits)
            if (self.inspected or self.release is not None or self.expired or
                    not early.trigger(j,x)):
                return u
            self.inspected=True
            m=self.model
            d,path,t,error,axes,key=early.forecast(arm,m,x,q,prev,ref)
            estimate=error+key@weights
            active=bool(np.linalg.norm(estimate)>threshold)
            log.append(dict(j=j,estimated=estimate.tolist(),active=active))
            if not active:
                return u
            radius=np.linalg.norm(error)
            direction=error@axes/max(radius,1.e-8)
            distance=float(np.clip(radius*.001-.020,0.,.110))
            self.drive,_=rate.inverse(arm,m,path,d,prev,ref,t,direction,distance)
            self.release=j
            return m.actor.act('optical',self.drive[0],q,prev,ref,limits)
    return Center


def check():
    p=_read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    return p


def run():
    p=check()
    deck=_read(N.PLAN)['deck']
    old=_read(BASE)
    s=_read(WEIGHTS)
    decisions=[]
    m=T.motor('prior')
    G.S.C.worker([1])
    a=G.S.M.WORLD[0][0]
    a.max_steps=1000000
    controller=policy(np.array(s['weights']['all']),s['threshold'],early.P.model.Arm(),decisions)
    start=process_time()
    with (patch.object(G,'Memory',T.Memory),N.course(a),patch.object(G.H.U.R.G,'Slow',controller)):
        g=G.E.J.F.X.native(INDEX,deck,m,T.Memory('carry',old['start']))
        g.update(protocol=_hash(PLAN),role='prior')
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault' and g['start']==old['start']
        assert G.S.match.verify_stream(g,deck,INDEX)==g['returns']
        N.S.check_game(g)
        live=decisions.copy()
        decisions.clear()
        clone,trace=G.E.verify(g,m,T.Memory('carry',g['start']),True)
        assert clone.state()==g['end'] and live==decisions
    first=T.first(INDEX,(old,g))
    match=s['rows'][p['matched']]
    assert first['matched'] and (first['j'],first['k'],first['step'])==(match['point'],match['leg'],match['j'])
    g.update(trace=trace,first=first,decisions=live,cpu=process_time()-start)
    _write(GAME,g)
    print(old['returns'],g['returns'],first,live,g['cpu'],flush=True)


def witness():
    p=check()
    game=_read(GAME)
    old=_read(BASE)
    assert game['protocol']==_hash(PLAN) and game['first']==T.first(INDEX,(old,game))
    assert N.opening(game)==N.opening(old)
    N.S.check_game(game)
    ready=_read(G.S.C.NEAR.source.PLAN)['ready']
    steps=[]
    with (G.S.C.speed.fast_court(),audit.W.court(ready) as (a,_),N.course(a),
          G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps=1000000
        count=0
        for pt in game['points']:
            record=audit.replay(a,pt,count)
            steps.append(record)
            count=record['count']['closing']
    assert game['complete'] and steps[-1]['count']['reason']=='arm_fault' and count==game['returns']
    r=_read(WEIGHTS)['rows'][p['matched']]
    pt=game['points'][r['point']]
    tick=pt['windows'][r['leg']]['t']+r['j']
    case=_read(rate.ROOT/f"case-{p['matched']:03}.json.gz")['results'][-1]
    tape=case['tape']
    changed=[i for i,u in enumerate(tape) if pt['actions'][tick+i]!=u]
    result=dict(protocol=_hash(PLAN),game=_hash(GAME),old=old['returns'],new=count,
                first=game['first'],decisions=game['decisions'],after_branch_differences=changed,
                steps=sum(s['steps'] for s in steps),contacts=sum(s['contacts'] for s in steps),points=steps)
    _write(ROOT/'summary.json',result)
    print({k:v for k,v in result.items() if k!='points'})


if __name__=='__main__':
    for step in sys.argv[1:]:
        {'design':design,'run':run,'witness':witness}[step]()
