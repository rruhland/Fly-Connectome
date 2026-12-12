"""Separate practice on successes from practice on failures without changing TT811."""
from pathlib import Path
from time import process_time,sleep
from statistics import mean
import sys

from . import tt811_audit as A, tt790_memory_audit as V
from .tt4_transfer_trial import _read,_write,_hash

J = A.J
F,C,H,D = J.F,J.C,J.C.H,J.D
ROOT = Path('artifacts/tt812_timing_credit')
PLAN = ROOT/'protocol.json'
ROLES = ('positive','negative')


def archive():
    return V.archives()[:2]+[[D.ROOT/f'TT786-{i:02}.json.gz' for i in range(24)]]


def teach(rows,key):
    s = H.Clock(key)
    for group in rows:
        for g in group:
            if key=='carry':
                assert g['start']==s.state()
            for v in g['trace']:
                x = v['clock']
                if x is not None:
                    s.update(x['x'],x['target'],v['legal'])
            if key=='carry':
                assert g['end']==s.state()
    return s.state()


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(v.__file__) for v in (A,J,V,F,C,H,D)]
    files += [Path(__file__),J.PLAN,D.PLAN,D.ROOT/'summary.json',*sum(archive(),[])]
    groups = [[_read(f) for f in a] for a in archive()]
    states = {key:teach(groups,key) for key in (*ROLES,'carry')}
    assert states['carry']==_read(J.PLAN)['start']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        states=states,method='Diagnostic added during the TT811 evaluation after the '
        'first two primary scores and signs of a divergent cold game. No change to '
        'the enrolled evaluation or its actors. Feed clocks the same 72 earlier '
        'trajectories as the primary, observing timing outcomes from wins alone '
        'or mistakes alone. Independent online updates with that same restriction '
        'in the fresh deck and identical motors. Use the primary or an earlier '
        'control only after checking activations and all movement commands. Native '
        'play from launch after any disagreement. Keep separate unchosen timing '
        'predictions on the actual primary history for assessment of accuracy.',
        gate='Require higher median and total with positive net first changes '
        'versus both restricted arms for two-sided advantage in play. Require '
        'lower mean absolute timing error on slow arrivals than both restricted '
        'arms for prediction. Report retention of earlier clock MAE within 10%.'))


def path(role,i):
    return ROOT/f'{role}-{i:02}.json.gz'


def origin(z):
    f = path(z['role'],z['index'])
    if z['source']:
        f = Path(z['source'])
        assert _hash(f)==z['digest']
    g = _read(f)
    assert not g.get('donor') and not g.get('source') and g['complete']
    assert g['index']==z['index'] and g['returns']==z['returns']
    return g


def run(role,slot,follow):
    assert role in ROLES
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    learner = F.Clock(role,p['states'][role])
    m = D.Motor()
    deck = F.T.check()['deck']
    F.S.C.worker([slot])
    F.S.M.WORLD[0][0].max_steps = 1000000
    for i in range(J.N):
        f = path(role,i)
        if f.exists():
            z = _read(f)
            assert z['protocol']==_hash(PLAN) and z['start']==learner.state()
            origin(z)
            learner = F.Clock(role,z['end'])
            continue
        while not F.path('carry',i).exists():
            if not follow:
                return
            sleep(4)
        start = process_time()
        initial = learner.state()
        candidates = [F.path(k,i) for k in ('carry','cold','reset','locked','gated')]
        if role=='negative':
            candidates.append(path('positive',i))
        for src in candidates:
            if not src.is_file():
                continue
            g = _read(src)
            if g.get('donor') or g.get('source'):
                continue
            assert g['protocol']==_hash(PLAN if src.parent==ROOT else J.PLAN)
            result = J.verify(g,m,learner)
            if result is None:
                continue
            learner,trace = result
            z = dict(index=i,source=str(src),digest=_hash(src),returns=g['returns'],complete=True)
            break
        else:
            g = F.X.native(i,deck,m,learner)
            copy,trace = J.verify(g,m,F.Clock(role,initial),True)
            assert copy.state()==learner.state()
            z = dict(g,source=None)
        assert F.S.match.verify_stream(g,deck,i)==z['returns']
        z.update(protocol=_hash(PLAN),role=role,start=initial,end=learner.state(),
                 trace=trace,cpu=process_time()-start)
        _write(f,z)
        print(role,i,z['returns'],bool(z['source']),learner.n,flush=True)


def timing(groups,now):
    models = {k:H.Clock(k if k not in ('locked','cold') else 'carry') for k in
              ('carry','positive','negative','locked','cold')}
    early = []
    for group in groups:
        for g in group:
            for v in g['trace']:
                c = v['clock']
                if c is None:
                    continue
                for key,m in models.items():
                    if key!='cold':
                        m.update(c['x'],c['target'],v['legal'])
        early.append(models['carry'].state())
    scores = {k:[] for k in models}
    for i,g in enumerate(now):
        assert models['carry'].state()==g['start']
        for j,v in enumerate(g['trace']):
            c = v['clock']
            if c is None or c['target'] is None:
                continue
            for key,m in models.items():
                scores[key].append(V.evaluate(m,v,i,j))
                if key!='locked':
                    m.update(c['x'],c['target'],v['legal'])
        assert models['carry'].state()==g['end']
    retained = []
    for group,state in zip(groups,early,strict=True):
        prev = H.Clock('carry',state)
        rows = [v['clock'] for g in group for v in g['trace'] if v['clock'] and v['clock']['target'] is not None]
        retained.append([mean(abs(m.predict(c['x'])[0]-c['target']) for c in rows)
                         for m in (prev,models['carry'])])
    return {k:V.metrics(v) for k,v in scores.items()},retained


def report():
    p = _read(PLAN)
    assert all(_hash(Path(k))==h for k,h in p['pins'].items())
    groups = [[_read(f) for f in a] for a in archive()]
    deck = F.T.check()['deck']
    results,comparisons = {},{}
    player = D.Motor()
    for role in ('carry',*ROLES):
        files = [(F.path if role=='carry' else path)(role,i) for i in range(J.N)]
        records = [_read(f) for f in files]
        games = [z if role=='carry' else origin(z) for z in records]
        mem = F.Clock(role,p['states'][role])
        for i,(z,g) in enumerate(zip(records,games,strict=True)):
            assert z['protocol']==_hash(J.PLAN if role=='carry' else PLAN)
            assert z['start']==mem.state() and F.S.match.verify_stream(g,deck,i)==z['returns']
            mem,trace = J.verify(g,player,mem,live=not z.get('source'))
            assert trace==z['trace'] and mem.state()==z['end']
        results[role] = dict(**A.R.brief([g['returns'] for g in games]),end=mem.n,
            cpu=sum(z['cpu'] for z in records),files=[_hash(f) for f in files])
        if role=='carry':
            base = records,games
            scores,retained = timing(groups,records)
        else:
            comparisons[role] = A.compare(base,(records,games),False)
        print(role,results[role]['median'],results[role]['total'],flush=True)
    play = all(A.R.beats(results['carry'],results[k]) and comparisons[k]['net']>0 for k in ROLES)
    benefit = all(scores['carry']['tail']<scores[k]['tail'] for k in ROLES)
    stable = all(v[1]<=1.1*v[0] for v in retained)
    print(play,benefit,stable)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results,comparisons=comparisons,
        timing=scores,retained=retained,play=play,benefit=benefit,stable=stable))


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        with J.context():
            if sys.argv[1]=='report':
                report()
            else:
                run(sys.argv[1],int(sys.argv[2]),'follow' in sys.argv[3:])
