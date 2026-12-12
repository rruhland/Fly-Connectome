"""Reissue wrist commands from public measurements and check task memories."""
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2060_wrist_switch as E
from .tt4_transfer_trial import _hash,_read,_write

T,M = E.T,E.M
ROOT = Path('artifacts/tt2061_switch_audit')


def report():
    p = _read(E.PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    nominal = T.F.audit.survey(_read(T.F.ROOT/'survey.json'))
    lens = T.F.calibrate()['checkpoint']
    proofs = _read(E.V.ROOT/'summary.json')['proofs']
    start = _read(E.A.END)['end']
    table = start['table']
    runs = {}
    files = [Path(__file__),E.PLAN,Path(E.__file__)]
    for role in E.ROLES:
        rows = []
        for i,(seed,key) in enumerate(E.JOBS):
            path = E.ROOT/f'{key}-{role}.json.gz'
            files.append(path)
            d = _read(path)
            assert d['protocol']==_hash(E.PLAN) and d['role']==role
            if not i or role!='carry':
                actor = M.player(nominal,np.asarray(d['limits']),lens,'static' if role=='static' else 'motor')
                assert actor.bounce.trials==0
            assert d['before']['bounce']==actor.bounce.state()
            t,proof = d['trial'],d['proof']
            assert t['seed']==seed and t['physics']==p['physics'][key] and t['view']=='wrist'
            assert t['ticks']==len(d['history'])<=270 and (t['reason'] or t['ticks']==270)
            assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
            actor.begin('bounce')
            for (obs,q,ref,x),u in zip(d['history'],t['actions'],strict=True):
                sight = None if obs is None else SimpleNamespace(center=np.asarray(obs[:2]),radius=obs[2])
                assert actor.command(sight,np.asarray(q),np.asarray(ref),obs).tolist()==u
                assert actor.history[-1][-1]==x
            assert actor.bounce.state()==d['changed']['bounce']==d['after']['bounce']
            assert d['before']['table']==d['changed']['table']
            assert d['before']['prior']==d['after']['prior']==start['prior']
            awards = [event for event in t['events'] if event['kind']=='bounce']
            assert len(awards)==t['score']
            assert [e['index'] for e in awards]==[k for k,_ in proof['verified']]
            count = next((j for j,e in enumerate(awards) if e['index']!=j+1),len(awards))
            row = dict(key=key,count=count,ticks=t['ticks'],gap=proof['gap'],reason=t['reason'],
                first=awards[0]['rise']*1000 if count else None,trials=actor.bounce.trials)
            if role=='carry':
                assert d['before']['table']==table
                g = d['game']
                ref = _read(E.R.pair(i))
                assert g==ref['game'] and E.digest_json(g)==ref['control']
                checks = [r for r in proofs if r['index']==i]
                assert len(checks)==len(g['points']) and all(r['digest']==_hash(E.R.pair(i)) for r in checks)
                assert g['table']==d['after']['table']
                table = g['table']
                row.update(returns=g['returns'],table_ticks=sum(len(pt['actions']) for pt in g['points']))
            else:
                assert d['before']['table']==d['after']['table']==start['table'] and d['game'] is None
                if role=='reset' and not i:
                    first = _read(E.ROOT/f'{key}-carry.json.gz')
                    assert first['trial']==t and first['rgb']==d['rgb']
            rows.append(row)
        runs[role] = dict(rows=rows,ten=sum(r['count']>=10 for r in rows),
            mae=mean(abs(r['first']-120) for r in rows) if all(r['count'] for r in rows) else None)
    a,b = runs['carry'],runs['reset']
    return dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        runs=runs,retained=True,benefit=a['ten']>b['ten'] and None not in (a['mae'],b['mae']) and a['mae']<b['mae'])


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['runs'])
