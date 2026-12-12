"""Exact public histories for advance preparation and post-strike training on the fixed drive."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np

from . import tt710_drive_replication as V, tt711_optical_reach as B
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

M,T,A = V.M,V.T,V.A
ROOT = Path("artifacts/tt712_drive_history")
PLAN = ROOT/"protocol.json"


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    files = [Path(__file__),Path(B.__file__),Path(M.__file__),Path(T.__file__),M.PLAN,
             M.BANK,V.PLAN,M.F.MODEL,M.C.S.MODEL,Path(T.game.__file__),Path(A.roi.__file__)]
    cases = []
    parents = set()
    for root,role in [(M.ROOT,'practice'),(V.ROOT,'transfer')]:
        files.append(root/'summary.json')
        cohort = set()
        for i,h in enumerate(_read(root/'summary.json')['results']['drive']['files']):
            f = root/f'drive-{i:02}.json.gz'
            src = _read(f)
            assert _hash(f)==h and src['complete']
            cohort.update(pt['card']['id'] for pt in src['points'])
            files.append(f)
            cases.append(dict(role=role,i=i,path=str(f),parent=src['points'][0]['card']['id'],
                              cost=sum(len(pt['actions']) for pt in src['points'])))
        assert not cohort & parents
        parents.update(cohort)
    _write(PLAN,dict(jobs=B.assign(cases),pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Reproduce both historical fixed drive panels from the camera and body. Keep every '
        'public packet from 14 ticks before the cue to 31 ticks after and the actual commands. '
        'Use all TT708 for practice and TT710 as historical transfer. Separate native adjudication '
        'from features. No new starts, no parameter changes or training on transfer.',
        gate='Every action, decision, event, placement, credit and award must reproduce. '
        'Require every offer to have a 25 packet causal history ending at cue +10.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    return p


def path(g):
    return ROOT/f"{g['role']}-{g['i']:02}.json.gz"


def play(g,pt,j,model):
    obs = []
    class Record(M.Player):
        def command(self,x,q,ref,stride,lo,hi):
            obs.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
            return super().command(x,q,ref,stride,lo,hi)
    with patch.object(T,'Player',Record):
        z = T.point(pt['card'],pt['shot'],j,pt['opening_count'],model,M.Memory('drive'))
    for k in ('actions','windows','events','placements','credit','reason','closing_count'):
        assert digest_json(z[k])==digest_json(pt[k]),(g['i'],j,k)
    assert len(obs)==len(pt['actions'])
    for k,(w,c,o) in enumerate(zip(pt['windows'],pt['credit'],rally_outcomes(pt['events']),strict=True)):
        t = w['t']+10
        assert t>=24 and obs[t-1]['q']==w['prev'] and all(obs[t][a]==w[a] for a in ('q','x','ref'))
        d = pt['placements']['delivered'][k]
        case = dict(id=pt['card']['id'],origin=g['path'],parent=g['parent'],point=j,leg=k,
                    width=pt['card']['exposure'],paid=o['legal'],arrival=A.receipts.arrival(pt['events'],d))
        assert c['legal']==o['legal']
        yield dict(case=case,first=k==0 and pt['opening_count']==0,onset=w['t'],eligible=True,
                   rim=bool(c['eligibility']['context'][0]*M.SCALE[0]>=.06),history=obs[t-24:t+22],
                   prefix=digest_json(pt['actions'][:t]),actions=pt['actions'][t:t+21])


def run(part):
    p = check()
    A.S.C.worker([part])
    with np.load(M.BANK) as data:
        model = M.Model(data)
    for g in p['jobs'][part]:
        f = path(g)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        src = _read(Path(g['path']))
        start = process_time()
        rows = [row for j,pt in enumerate(src['points']) for row in play(g,pt,j,model)]
        assert len(rows)==src['returns']+1
        _write(f,dict(protocol=_hash(PLAN),game=g,rows=rows,cpu=process_time()-start))
        print(g['role'],g['i'],len(rows),round(process_time()-start,2),flush=True)


def collect(role):
    files,rows,cpu,ticks = {},[],0.,0
    for g in sorted((c for jobs in check()['jobs'] for c in jobs if c['role']==role),key=lambda v:v['i']):
        f = path(g)
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['game']==g
        rows.extend(z['rows'])
        files[f.name] = _hash(f)
        cpu += z['cpu']
        ticks += g['cost']
    return rows,dict(files=files,cpu=cpu,ticks=ticks)


def report():
    out = {}
    arrivals = set()
    for role,n,flags in [('practice',349,32),('transfer',344,41)]:
        rows,z = collect(role)
        keys = {r['case']['arrival'] for r in rows}
        assert len(rows)==n and sum(r['rim'] for r in rows)==flags
        assert len(keys)==n and not keys & arrivals and all(len(r['history'])>=25 for r in rows)
        arrivals.update(keys)
        assert sum(r['first'] for r in rows)==24
        z.update(offers=n,rim=flags,short=sum(len(r['history'])<46 for r in rows))
        out[role] = z
        print(role,{k:v for k,v in z.items() if k!='files'})
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=out))


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd in ('report','design'):
        globals()[cmd]()
    else:
        with M.context():
            run(int(cmd))
