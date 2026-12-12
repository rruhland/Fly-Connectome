"""Eight fresh wrist-only TT478 starts, with a fixed TT1123 optical fit."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import tt1054_witness as witness, tt1124_wrist_transfer as J
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

T, P, C, L = J.T, J.P, J.C, J.L
ROOT = Path('artifacts/tt1126_wrist_fresh')
PLAN = ROOT/'protocol.json'
SEED, N = 11261212, 8


def allocate():
    """Keep TT905 measured-release de-duplication and include four-digit studies."""
    alloc = C.source.J.F.F.A.roster
    scan = alloc.S.C.NEAR.source.G
    files = set(scan.manifests(before=10000))
    for d in ROOT.parent.glob('tt[0-9]*'):
        if d==ROOT:
            continue
        for pat in ('**/*protocol.json','*plan.json','*deck*.json','*allocation*.json',
                    '*starts.json','**/streak-*.json.gz','*enrollment.json'):
            files.update(d.glob(pat))
    with (patch.multiple(alloc,ROOT=ROOT,SEED=SEED,NEW={'panel':N}),
          patch.object(scan,'manifests',lambda before:sorted(files))):
        decks,count = alloc.fresh_decks()
    roster = {str(f):_hash(f) for f in sorted(files)}
    return decks['panel'],count,roster


def design():
    assert not PLAN.exists() and _read(J.ROOT/'summary.json')['signal']
    J.checked()
    ROOT.mkdir(exist_ok=True)
    deck,count,roster = allocate()
    _write(ROOT/'sources.json.gz',roster)
    hashes = set(deck['fingerprints'].values())
    assert len(hashes)==N+16
    for p in (C.source.PLAN,T.PLAN):
        assert not hashes.intersection(_read(p)['deck']['fingerprints'].values())
    assert all(c['exposure']==('compact' if i%2==0 else 'lateral')
               for i,c in enumerate(deck['assessment']))
    files = [Path(m.__file__) for m in (T,T.match,L,L.player,C,C.source,C.source.J.F.F.A.roster,
                                      P,P.R,J,witness)]
    files += [Path(__file__), ROOT/'sources.json.gz', T.PLAN, L.PLAN, C.PLAN, C.START,
              L.player.DEFAULT, C.OPTIC, P.PLAN, P.FIT, J.PLAN, J.ROOT/'summary.json']
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(deck=deck,allocator_files=count,seed=SEED,pins=pins,
        feed_sha256=_hash(T.match.motor.G.FEEDS),role='wrist',method='TT1054 57 degree '
        'wrist body and camera, TT1123 calibration and optical fit, TT937 before-confirmation '
        'motor. One 30 Hz wrist RGB and capture-time encoders, ordinary 60 Hz joint control. '
        'Carry motor learning through all eight new TT478 assignments and successive '
        'opponent-loss continuations. Uncapped to first arm fault, serve unpaid. '
        'Same TT905 allocator including earlier four-digit plans. No between-start tuning.',
        stop='After four complete streaks, stop at three or more zeros, or median below '
        'the original TT1054 wrist median of two. Otherwise play all eight. '
        'Replay each completed game with the TT1054 independent witness. '
        'Report all scores, median, zeros, total and opponent answers. Small pilot only.'))
    print('sealed',count,_hash(PLAN),flush=True)


def stop(scores):
    return len(scores)>=4 and (scores[:4].count(0)>=3 or median(scores[:4])<2)


def checked():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['feed_sha256']==_hash(T.match.motor.G.FEEDS)
    return p


def path(i):
    return ROOT/f'wrist-{i:02}.json.gz'


def audit(i,deck,previous):
    d = _read(path(i))
    assert d['protocol']==_hash(PLAN) and d['complete'] and d['index']==i and d['role']=='wrist'
    assert d['before']==digest_json([previous,_read(C.START)])
    assert d['registration']==_read(C.START)
    assert T.match.verify_stream(d,deck,i)==d['returns']
    assert d['end']['rule']==_read(L.player.DEFAULT)['rule']
    return d


def run(core):
    deck = checked()['deck']
    scores = []
    with C.world(core) as env,patch.object(L,'WristOnly',P.WristPhase):
        env[0].max_steps = 1000000
        agent = L.player.OnlinePlayer()
        memory = C.eye.Registration(_read(C.START))
        for i in range(N):
            if stop(scores):
                break
            previous = agent.memory.state()
            if path(i).exists():
                d = audit(i,deck,previous)
                scores.append(d['returns'])
                agent.restore(d['end'])
                continue
            start = process_time()
            rec = dict(protocol=_hash(PLAN),index=i,role='wrist',points=[],returns=0,
                       before=digest_json([previous,memory.checkpoint()]),complete=False)
            while not rec['complete']:
                with C.S.C.NEAR.local.partner.enabled([]):
                    row = T.point(env,'wrist',agent,memory,deck,i,len(rec['points']),rec['returns'])
                rec['points'].append(row)
                rec.update(complete=row['reason']=='arm_fault',returns=row['closing_count'])
            assert T.match.verify_stream(rec,deck,i)==rec['returns']
            assert memory.checkpoint()==_read(C.START)
            rec.update(end=agent.checkpoint(),registration=memory.checkpoint(),cpu=process_time()-start)
            _write(path(i),rec)
            scores.append(rec['returns'])
            print(i,'complete',scores,len(rec['points']),round(rec['cpu'],1),flush=True)


def completed():
    deck = checked()['deck']
    state = _read(L.player.DEFAULT)['state']
    games = []
    for i in range(N):
        if stop([g['returns'] for g in games]):
            assert not path(i).exists()
            break
        game = audit(i,deck,state)
        games.append(game)
        state = game['end']['state']
    return games


def verify():
    missing = [i for i,_ in enumerate(completed()) if not (ROOT/f'replay-wrist-{i:02}.json').exists()]
    if missing:
        with patch.multiple(T,ROOT=ROOT,PLAN=PLAN):
            witness.run('wrist',missing,False)


def report():
    games = completed()
    scores = [g['returns'] for g in games]
    proof = []
    for i,g in enumerate(games):
        f = ROOT/f'replay-wrist-{i:02}.json'
        r = _read(f)
        assert r['protocol']==_hash(PLAN) and r['source']==_hash(path(i))
        assert r['script']==_hash(Path(witness.__file__))
        assert r['returns']==g['returns']==sum(r['stretches'])
        assert r['points'][-1]['adjudication']['own_received_fault']
        proof.append(dict(source=r['source'],replay=_hash(f),stretches=r['stretches'],
                          answered=r['answered'],controls=r['controls']))
    summary = dict(protocol=_hash(PLAN),scores=scores,median=median(scores),total=sum(scores),
                   zeros=scores.count(0),stopped=stop(scores),verified=proof,
                   longest_point=max(max(r['stretches']) for r in proof),
                   controls=sum(r['controls'] for r in proof),answered=sum(r['answered'] for r in proof))
    _write(ROOT/'summary.json',summary)
    print({k:v for k,v in summary.items() if k!='verified'},flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('design','run','verify','report'))
    parser.add_argument('--core',type=int,default=1)
    opts = parser.parse_args()
    if opts.stage=='run':
        run(opts.core)
    else:
        globals()[opts.stage]()
