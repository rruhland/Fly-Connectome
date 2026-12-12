"""Transfer the post-practice player to four historical blocks outside TT848 play."""
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch
import sys
from . import tt861_dual_retention as R
from .tt4_transfer_trial import _read,_write,_hash

J,M,W,X,U = R.J,R.M,R.W,R.X,R.U
ROOT = Path('artifacts/tt865_return_transfer')
PLAN = ROOT/'protocol.json'
LAST = R.ROOT/'game-23.json.gz'
INDICES = list(range(8,16))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(R.ROOT/'summary.json')
    assert s['retained'] and s['files'][-1]==_hash(LAST)
    files = [Path(v.__file__) for v in (R,U,M,J,W,X.M,J.F.X,R.R)]
    files += [Path(__file__),LAST,R.ROOT/'summary.json',R.PLAN,U.PLAN,X.M.PLAN,X.W.L.PLAN]
    decks = _read(X.M.PLAN)['decks']
    groups = _read(X.W.L.PLAN)['sources']
    for g in groups:
        files.extend(Path(g[i]) for i in INDICES)
    assert not set(INDICES)&set(X.M.indices(4))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        decks=decks,groups=groups,indices=INDICES,
        method='TT859 learner from TT861 endpoint on four historical TT830 '
        'panels, indices 8 to 15. Alternating compact and lateral. Outside '
        'TT848 pilot but includes TT811 known opening fault. Other play '
        'including left practice and previous stroke diagnostics may overlap. '
        'Start each block at the same checkpoint and learn continuously. '
        'Compare to the older TT806 games with their own historical prior. '
        'TT829 reuse only on identical commands and activations. Real partner '
        'and full game required from launch on any departure. Examine all '
        '32 regardless of streak, no fresh credit. TT864 is a separate branch.',
        gate='For a prospective release require median >=30, <=1 immediate, '
        'at least half reaching 30, >=99% replies, higher pooled median than '
        'TT806 with no fewer reaching 30 and nondecreasing lateral median. '
        'Report block scores and all costs before fresh qualification.'))


def path(n,i):
    return ROOT/f'carry-{n}-{i:02}.json.gz'


def run(n):
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    J.S.C.worker([n])
    J.S.M.WORLD[0][0].max_steps = 1000000
    deck = p['decks'][n]
    mem = U.Memory('carry',_read(LAST)['end'])
    m = X.M.Motor()
    m.wing = W.Wing(m)
    with (patch.object(M,'Memory',U.Memory),M.context(),patch.object(J.S.M.C.core,'draw',W.A.DRAW)):
        for i in p['indices']:
            f = path(n,i)
            old = _read(Path(p['groups'][n][i]))
            assert J.S.match.verify_stream(old,deck,i)==old['returns']
            start = mem.state()
            if f.exists():
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['start']==start
                g = z['physical'] or old
                mem,trace = (J.verify(g,m,mem,True) if z['physical'] else R.R.reuse(g,m,mem))
                assert mem.state()==z['end'] and trace==z['trace']
            else:
                now = process_time()
                check = R.R.reuse(old,m,mem)
                if check is None:
                    g = J.F.X.native(i,deck,m,mem)
                    copy,trace = J.verify(g,m,U.Memory('carry',start),True)
                    assert copy.state()==mem.state()
                else:
                    g = old
                    mem,trace = check
                z = dict(start=start,end=mem.state(),protocol=_hash(PLAN),
                    physical=g if check is None else None,index=i,panel=n,trace=trace,cpu=process_time()-now)
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                assert J.S.match.verify_stream(g,deck,i)==g['returns']
                _write(f,z)
            print(n,i,old['returns'],g['returns'],bool(z['physical']),len(mem.lessons),flush=True)


def stats(scores,answers):
    return dict(X.M.stats(scores),lateral=median(scores[1::2]),compact=median(scores[::2]),
        replies=sum(answers),rate=sum(answers)/sum(scores))


def report():
    p = _read(PLAN)
    scores,answers = [[],[]],[[],[]]
    files,live = {},[]
    cpu = 0.
    for n,deck in enumerate(p['decks']):
        state = _read(LAST)['end']
        for i in p['indices']:
            f = path(n,i)
            files[f.name] = _hash(f)
            z = _read(f)
            assert z['start']==state and z['protocol']==_hash(PLAN)
            state = z['end']
            if z['physical']:
                live.append([n,i])
            cpu += z['cpu']
            old = _read(Path(p['groups'][n][i]))
            for j,g in enumerate((old,z['physical'] or old)):
                assert J.S.match.verify_stream(g,deck,i)==g['returns']
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                assert g['points'][0]['card']['exposure']==('lateral' if i%2 else 'compact')
                scores[j].append(g['returns'])
                answers[j].append(sum(o['powered'] for pt in g['points'] for o in M.P.rally_outcomes(pt['events'])))
    b,a = [stats(v,w) for v,w in zip(scores,answers)]
    ok = (a['median']>=30 and a['zeros']<=1 and a['reached']>=max(16,b['reached'])
          and a['rate']>=.99 and a['median']>b['median'] and a['lateral']>=b['lateral'])
    print(a,b,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,live=live,old=b,carry=a,
                                   cpu=cpu,advance=ok))


if __name__=='__main__':
    cmd = sys.argv[1]
    globals()[cmd]() if cmd in ('design','report') else run(int(cmd))
