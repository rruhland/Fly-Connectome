"""Retest the old physical movement on cues affected by extended left practice."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt823_competence as M, tt814_rebound_games as R
from .tt4_transfer_trial import _read,_write,_hash

W,S = M.W,M.S
ROOT = Path('artifacts/tt825_wing_retention')
PLAN = ROOT/'protocol.json'
NAMES = (*R.D.NAMES,'TT811')
END = M.path('carry',17)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = M.check()
    before = M.initial(p,'carry')
    after = M.Memory('carry',_read(END)['end'])
    assert _read(END)['protocol']==_hash(M.PLAN)
    files = [Path(v.__file__) for v in (W,R,M,S)]
    files += [Path(__file__),M.PLAN,W.PLAN,W.ROOT/'summary.json',END,R.D.PLAN,M.J.PLAN]
    cases = []
    for n,name in enumerate(NAMES):
        for i in range(24):
            f,g = R.source(name,i)
            files.append(f)
            for j,q in enumerate(g['points']):
                for k,(w,c) in enumerate(zip(q['windows'],q['credit'],strict=True)):
                    x = w['ticks'][0]['x']
                    if k+q['opening_count']>=30 or not W.cue(x):
                        continue
                    use = [m.choose(W.key(x))['use'] for m in (before,after)]
                    cases.append(dict(idx=len(cases),file=str(f),parent=24*n+i,j=j,leg=k,
                        t=w['t'],paid=c['legal'],use=use,first=not q['opening_count'] and not k,
                        arrival=W.A.receipts.arrival(q['events'],q['placements']['delivered'][k])))
    jobs = [[],[],[],[]]
    for c in sorted(cases,key=lambda c:-c['t']):
        min(jobs,key=lambda q:sum(x['t']+350 for x in q)).append(c)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},jobs=jobs,
        method='TT806 plus TT811, all left cues at onset in the first 30 of each '
        'historical streak. Earlier eligibility and mistakes inspected. Reissue '
        'signed physical commands to the cue. Native live arm with nine TT820 '
        'lessons, reissue to award. Contrast always using the lessons vs old '
        'movement and competence memory before and after TT823 carry. Isolate '
        'the effect of transfer by preserving the historical timing memory for '
        'unchanged movements. All non-left cues unchanged by construction. '
        'Single decision retention only, no credit for streaks.',
        gate='Seek zero losses of old legal openings, no more than one old win '
        'lost overall, at least as many legal as baseline across these receipts '
        'and at least as many as before practice minus one. For each policy also '
        'report switch count. No retrospective signal or threshold changes.'))
    print(len(cases),sum(c['paid'] for c in cases),flush=True)


def path(c):
    return ROOT/f"trial-{c['idx']:02}.json.gz"


def check():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    return p


def run(i):
    p = check()
    S.C.worker([i])
    S.M.WORLD[0][0].max_steps = 1000000
    m = W.Wing(M.J.D.Motor())
    for c in p['jobs'][i]:
        f = path(c)
        if f.exists():
            assert _read(f)['protocol']==_hash(PLAN)
            continue
        start = process_time()
        source = Path(c['file'])
        def read(f):
            return dict(point=_read(f)['points'][c['j']]) if source==f else _read(f)
        with (patch.object(W,'source',lambda _:source),patch.object(W,'_read',read),
              patch.object(S.M.C.core,'draw',W.A.DRAW),S.C.NEAR.local.partner.enabled([])):
            ans = W.trial(m,c)
        _write(f,dict(protocol=_hash(PLAN),cpu=process_time()-start,**ans))
        print(i,c['idx'],c['paid'],ans['replay']['legal'],c['use'],flush=True)


def report():
    p = check()
    rows = []
    for c in sorted(sum(p['jobs'],[]),key=lambda c:c['idx']):
        f = path(c)
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and z['case']==c and z['replay']['commands']==W.digest_json(z['tape'])
        a,b = c['paid'],z['replay']['legal']
        rows.append(dict(c,legal=[a,b,*[b if use else a for use in c['use']]],digest=_hash(f),cpu=z['cpu']))
    s = W.stats(rows)
    panels = {name:W.stats([r for r in rows if r['parent']//24==j]) for j,name in enumerate(NAMES)}
    switches = [sum(r['use'][j] for r in rows) for j in range(2)]
    opening = [sum(r['first'] and r['paid'] and not r['legal'][j] for r in rows) for j in range(4)]
    def passes(i):
        return (not opening[i] and s['loss'][i]<=1 and s['legal'][i]>=s['legal'][0] and
                (i!=3 or s['legal'][i]>=s['legal'][2]-1))
    print(s,switches,opening,passes(1),passes(3))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),pooled=s,panels=panels,switches=switches,
        opening=opening,rows=rows,imitate=passes(1),after=passes(3),cpu=sum(r['cpu'] for r in rows)))


if __name__=='__main__':
    arg = sys.argv[1]
    globals()[arg]() if arg in ('design','report') else run(int(arg))
