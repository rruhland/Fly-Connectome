"""Combine a carried timing estimate with the previously tested wide returns."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt783_cross_roster as X, tt758_wide_response as W
from .tt4_transfer_trial import _read,_write,_hash

C,P,S,T,G = X.C,X.P,X.S,X.T,X.G
ROOT = Path('artifacts/tt788_combined')
PLAN = ROOT/'protocol.json'
ROSTERS = ('TT775','TT783')


def path(name,i):
    return ROOT/f'{name}-{i:02}.json.gz'


def baseline(name,i):
    if name=='TT775':
        return C.resolve('carry',i)[0]
    return Path(_read(X.path('transfer',i))['origin'])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (X,C,P,S,T,G,W,W.L,G.L,G.L.D,C.H)]
    files.extend([Path(__file__),C.PLAN,X.PLAN,W.PLAN,W.ROOT/'summary.json',P.H.MODEL,G.L.D.BANK,
                  C.ROOT/'summary.json',X.ROOT/'summary.json',X.SEED])
    decks,starts = {},{}
    for name in ROSTERS:
        decks[name] = _read(C.PLAN if name=='TT775' else X.PLAN)['deck']
        starts[name] = _read(C.path('carry',0) if name=='TT775' else X.path('transfer',0))['start']
        for i in range(24):
            files.extend([baseline(name,i),C.path('carry',i) if name=='TT775' else X.path('transfer',i)])
    _write(PLAN,dict(decks=decks,starts=starts,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Historical TT775 and TT783 panels with exactly their own initial timing memory. '
        'Causal TT775 clock updates on every award. Add unchanged TT758 on ordinary movements '
        'only. TT761 improved matched wide but shortened games on the second roster before '
        'the timing learner existed. Broad warning also seen in TT787. Test complementary '
        'coverage. One sequential pass per roster. Reuse baseline only with every activation '
        'and movement command matched, regenerate all learning traces. Mismatches require '
        'full native playback from the assigned start, including any further serves. '
        'No learning across the two experimental arms. No qualification.',
        gate='Seek pooled lateral median and total improvement, >=4 net first saves pooled '
        'and <=1 immediate per roster. For promotion require both lateral medians increase, '
        'compact medians preserved and >=99% pooled replies. Separately report first changed '
        'strokes and full games, with TT775 and TT783 originals.'))


class Motor(G.L.D.Field):
    def readout(self,memory,x,q,prev,ref,d):
        d,e = super().readout(memory,x,q,prev,ref,d)
        # The slow movement calls Field.finish with its own frozen height rule.
        if isinstance(memory,C.Memory) and W.flagged(x):
            role,u = W.response(self,*W.feature(self,x,q,prev,ref,d))
            if u is not None:
                d = d+u
                e = dict(e,wide=role)
        return d,e


def resolve(name,i):
    f = path(name,i)
    z = _read(f)
    assert z['protocol']==_hash(PLAN) and z['index']==i and z['complete'] and z['name']==name
    if not z['donor']:
        return z,z
    q = baseline(name,i)
    assert z['donor']==_hash(q)
    g = _read(q)
    assert g['complete'] and g['index']==i and g['returns']==z['returns']
    return z,g


def run(name,slot):
    assert name in ROSTERS
    p = T.check()
    S.C.worker([slot])
    S.M.WORLD[0][0].max_steps = 1000000
    deck = p['decks'][name]
    m = Motor()
    mem = C.Memory('carry',p['starts'][name])
    for i in range(24):
        f = path(name,i)
        if f.exists():
            z,g = resolve(name,i)
            assert z['start']==mem.state() and S.match.verify_stream(g,deck,i)==z['returns']
            mem = C.Memory('carry',z['end'])
            continue
        start = process_time()
        h = baseline(name,i)
        g = _read(h)
        initial = mem.state()
        check = C.verify(g,m,mem)
        if check is not None:
            mem,trace = check
            z = dict(complete=True,index=i,returns=g['returns'],start=initial,end=mem.state(),donor=_hash(h))
        else:
            g = X.native(i,deck,m,mem)
            copy,trace = C.verify(g,m,C.Memory('carry',initial),True)
            assert g['end']==copy.state()==mem.state()
            z = dict(g,donor=None)
        assert S.match.verify_stream(g,deck,i)==z['returns']
        z.update(protocol=_hash(PLAN),name=name,trace=trace,cpu=process_time()-start)
        _write(f,z)
        print(name,i,z['returns'],bool(z['donor']),mem.n,round(z['cpu'],2),flush=True)


def context():
    return patch.object(X,'PLAN',PLAN)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with P.M.context(),P.C.context(),context(),X.context(),patch.object(G,'Movement',C.Motion):
            run(sys.argv[1],int(sys.argv[2]))
