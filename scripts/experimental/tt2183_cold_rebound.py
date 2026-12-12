"""Isolate the contribution of TT1991's table rebound prior on AA through AD."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2182_gravity_transfer as X
from .tt4_transfer_trial import _read,_write,_hash

E,M,G,T = X.E,X.M,X.G,X.G.T
ROOT = Path('artifacts/tt2183_cold_rebound')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    p = _read(X.PLAN)
    files = [Path(__file__),Path(X.__file__),X.PLAN]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(p,roles=['cold'],method='Same AA to AD releases, reset each '
        'time, replace only initial response with the historical cold value '
        'of 0.5. Keep table arm, calibration, height, gravity and tilt updates. '
        'Additional control on an assigned gravity panel, not an independent '
        'replication. Compare to TT2182 reset.',
        gate='Require an additional ten-flight run and lower first-rise error '
        'vs cold to credit table response. Keep other transfer priors explicit.'))


def player(nominal,limits,lens,role):
    actor = X.player(nominal,limits,lens,'motor')
    actor.bounce.e = .5
    return actor


def run():
    design()
    with X.study(),patch.multiple(E,ROOT=ROOT,PLAN=PLAN,ROLES=['cold']),patch.object(M,'player',player):
        E.run('cold',3)


def report():
    files = [PLAN,X.PLAN]
    nominal = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    lens = T.F.calibrate()['checkpoint']
    rows = []
    for seed,k in X.JOBS:
        pair = ROOT/f'{k}-cold.json.gz',X.ROOT/f'{k}-reset.json.gz'
        files.extend(pair)
        metrics = {}
        for role,path in zip(('cold','reset'),pair,strict=True):
            d = _read(path)
            assert d['protocol']==_hash(PLAN if role=='cold' else X.PLAN)
            assert d['role']==role and d['game'] is None
            t,p = d['trial'],d['proof']
            assert t['seed']==seed and t['physics']==_read(PLAN)['physics'][k] and t['view']=='wrist'
            assert t['ticks']==len(d['history'])<=270 and (t['reason'] or t['ticks']==270)
            assert p['gap']>0 and p['trace']==t['motor']['goals_and_force_sha256']
            actor = (player if role=='cold' else X.player)(nominal,np.array(d['limits']),lens,'motor')
            assert actor.bounce.state()==d['before']['bounce'] and not actor.bounce.trials
            actor.begin('bounce')
            for (obs,q,ref,x),u in zip(d['history'],t['actions'],strict=True):
                sight = None if obs is None else SimpleNamespace(center=np.asarray(obs[:2]),radius=obs[2])
                assert actor.command(sight,np.asarray(q),np.asarray(ref),obs).tolist()==u
                assert actor.history[-1][-1]==x
            assert actor.bounce.state()==d['changed']['bounce']==d['after']['bounce']
            assert d['before']['table']==d['after']['table']
            awards = [e for e in t['events'] if e['kind']=='bounce']
            assert len(awards)==t['score'] and [e['index'] for e in awards]==[j for j,v in p['verified']]
            n = next((j for j,e in enumerate(awards) if e['index']!=j+1),len(awards))
            metrics[role] = dict(first=1000*awards[0]['rise'] if n else None,count=n,awards=len(awards),
                ticks=t['ticks'],reason=t['reason'])
        rows.append(dict(key=k,**metrics))
    stats = {}
    for k in ('cold','reset'):
        first = [abs(r[k]['first']-120) for r in rows if r[k]['count']]
        stats[k] = dict(ten=sum(r[k]['count']>=10 for r in rows),
                        mae=float(np.mean(first)) if len(first)==len(rows) else None)
    a,b = stats['reset'],stats['cold']
    return dict(pins={str(f):_hash(f) for f in files},rows=rows,stats=stats,
                passed=a['ten']>b['ten'] and None not in (a['mae'],b['mae']) and a['mae']<b['mae'])


if __name__=='__main__':
    if sys.argv[1]=='run':
        run()
    else:
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['rows'],s['stats'],s['passed'])
