"""Prospective transfer to new rapid physical games, one online player per branch."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1202_stroke_boundary as V
from .tt4_transfer_trial import _read,_write,_hash

P,N = V.P,V.N
G,L,T = N.G,N.L,N.T
ROOT = Path('artifacts/tt1203_fresh_switch')
PLAN = ROOT/'protocol.json'
ROLES = ('prior','added')
COUNT = 12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(P.PLAN)
    scores = _read(P.ROOT/'summary.json')['rows']
    assert sum(r['after']-r['before'] for r in scores)>=2
    assert sum(r['before'] and not r['after'] for r in scores)<=1
    with patch.multiple(L.A,ROOT=ROOT,SEED=12031212,N=COUNT):
        deck,count,sources = L.A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    for f in (N.PLAN,L.PLAN,L.A.PLAN,L.A.T.PLAN,T.PLAN):
        assert not set(deck['fingerprints'].values()).intersection(_read(f)['deck']['fingerprints'].values())
    src = N.ROOT/'prior-11.json.gz'
    assert _hash(src)==_read(N.ROOT/'prior.json')['files'][-1]
    files = [Path(__file__),Path(V.__file__),V.PLAN,V.ROOT/'summary.json',P.PLAN,
             P.ROOT/'summary.json',src,N.ROOT/'prior.json',ROOT/'sources.json.gz']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=p['pins'],deck=deck,indices=list(range(COUNT)),roles=ROLES,
        start=_read(src)['end'],allocator_files=count,
        method='Prospective rapid TT1180 roster. Start from TT1187 incumbent '
        'endpoint in both roles, independently carried timing and skill '
        'memory. Added inserts TT1200 optical teacher lessons into the '
        'current slow motor from +10. No changes on earlier ticks, no '
        'planner at play. All complete, same openings and reply law. '
        'Serves unpaid and partner errors preserve count. TT1185 changes '
        'and TT919 public command checks for both. Practice only.',
        gate='Advance with at least two net first differing shots saved '
        'and no opening regression, higher total and median, no extra '
        'zero starts. Require at least 99% replies to credit the partner. '
        'If few matched interventions, report the count before any larger run.'))


def attach(m):
    examples = list(P.lessons(m))
    cache = {}
    for base in (m,m.extra,m.early):
        prepared,ids = P.augment(base,examples,None)
        prepared.extra = None
        cache[id(base)] = prepared
    class Learned(G.H.Slow):
        def command(self,j,x,q,prev,ref,limits):
            if j==10:
                if P.H.high(x) and self.model.extra is not None:
                    self.model = self.model.extra
                self.model = cache[id(self.model)]
            return super().command(j,x,q,prev,ref,limits)
    return Learned


def run(role,slot):
    m = T.motor('prior')
    policy = attach(m) if role=='added' else G.H.Slow
    summarize = G.P.summarize
    def actual(points,grid):
        c = summarize(points,grid)
        del c['by_request']
        return c
    @contextmanager
    def context(a):
        with N.course(a),patch.object(G.H.U.R.G,'Slow',policy):
            yield
    with (patch.multiple(G,ROOT=ROOT,PLAN=PLAN,ROLES=ROLES,INDICES=list(range(COUNT)),
                         motor=lambda _:m,Memory=T.Memory,context=context,check_families=N.S.check_game),
          patch.object(G.P,'summarize',actual)):
        G.run(role,int(slot))


def report():
    p = _read(PLAN)
    groups,reports = [],{}
    for role in ROLES:
        ref = _read(ROOT/f'{role}.json')
        games = []
        for i,h in enumerate(ref['files']):
            f = ROOT/f'{role}-{i:02}.json.gz'
            assert _hash(f)==h
            g = _read(f)
            assert g['start']==(games[-1]['end'] if games else p['start'])
            assert g['protocol']==_hash(PLAN)
            games.append(g)
        assert len(games)==COUNT
        groups.append(games)
        reports[role]=dict(digest=_hash(ROOT/f'{role}.json'),stats=ref['stats'],
            switches=L.metrics.summarize(L.metrics.records(games)),rate=ref['coverage']['reply_rate'])
    changes = []
    for i,(a,b) in enumerate(zip(*groups,strict=True)):
        assert N.opening(a)==N.opening(b)
        r = T.first(i,(a,b))
        if r is not None:
            changes.append(r)
    print([reports[k]['stats'] for k in ROLES],changes)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),changes=changes,reports=reports))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
