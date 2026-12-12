"""Decompose opposed outcomes of the same online switch into earlier public rewards."""
from pathlib import Path
import numpy as np
from . import tt1604_credit_audit as W
from .tt4_transfer_trial import _hash,_read,_write
ROOT = Path('artifacts/tt1606_reward_trace')
G,F = W.G,W.F


def load(folder,mode,i):
    return _read(folder/mode/f'fixed-{i:02}.json.gz')


def exit_velocity(p,k):
    t = p['placements']['delivered'][k]['near_contact']['time']
    return next(e['velocity'] for e in p['events'] if e.get('collider')=='learner_racket' and e['time']>=t)


def measure(folder):
    g = load(folder,'online',2)
    h = load(folder,'frozen',2)
    p,r = [game['points'][0] for game in (g,h)]
    w = p['windows'][1]
    end = w['t']+6
    e,b = [pt['credit'][1]['eligibility'] for pt in (p,r)]
    assert e['program']==17 and b['program']==0
    assert e['estimate']==b['estimate'] and p['actions'][:end]==r['actions'][:end]
    assert w['ticks'][:7]==r['windows'][1]['ticks'][:7] and w['pre']==r['windows'][1]['pre']
    q = np.array(e['estimate'])
    history = [(pt['card']['id'],c) for i in (0,1) for pt in load(folder,'online',i)['points']
               for c in pt['credit'] if 'estimate' in (c['eligibility'] or {})]
    m = W.learner('online')
    base = m.predict(q)[[0,17]]
    assert m.choose(q)==0
    terms = []
    for launch,c in history:
        v = c['eligibility']
        z = np.array(v['estimate'])
        assert m.choose(z)==v['program']
        before = m.predict(q)[[0,17]]
        m.feedback(z,v['program'],c['legal'])
        terms.append(dict(launch=launch,program=v['program'],paid=c['legal'],
                          contribution=(m.predict(q)[[0,17]]-before).tolist()))
    actual = m.predict(q)[[0,17]]
    assert W.history(m)==g['start']['credit_updates'] and m.choose(q)==17
    leave = []
    for i in range(len(history)):
        l = W.learner('online')
        stable = True
        for j,(_,c) in enumerate(history):
            v = c['eligibility']
            z = np.array(v['estimate'])
            stable = stable and l.choose(z)==v['program']
            if i!=j:
                l.feedback(z,v['program'],c['legal'])
        leave.append(dict(prefix_stable=stable,choice=l.choose(q)))
    t = w['ticks'][6]
    return dict(launch=p['card']['id'],before=base.tolist(),after=actual.tolist(),
        paid=[pt['credit'][1]['legal'] for pt in (p,r)],camera=t['x'],joints=t['q'][:5],
        exit=[exit_velocity(pt,1) for pt in (p,r)],terms=terms,leave_one_out=leave)


def run():
    ROOT.mkdir(exist_ok=True)
    folders = [G.ROOT,F.ROOT]
    files = [Path(__file__),Path(W.__file__),Path(G.V.__file__),G.BANK]
    for d in folders:
        for mode in ('online','frozen'):
            files.extend(d/mode/f'fixed-{i:02}.json.gz' for i in range(3))
    rows = [measure(d) for d in folders]
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
         method='After inspecting the two first divergent 17 vs ordinary choices at '
         'the first return after opening in slot 2, account for each preceding '
         'update on the query scores. Hold the preceding actions fixed, remove '
         'one chosen reward and recompute all subsequent residuals. Mark if the '
         'previous choices themselves would change. No new native claims.',rows=rows))
    for r in rows:
        print(r['launch'],r['before'],r['after'],r['terms'],r['leave_one_out'])


if __name__=='__main__':
    run()
