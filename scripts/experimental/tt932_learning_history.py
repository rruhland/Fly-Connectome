"""Reconstruct the full earlier clock and measure effective changes on TT905's first half."""
from pathlib import Path
from time import process_time
from types import SimpleNamespace
import sys
import numpy as np
from . import tt905_confirmation as H
from .tt4_transfer_trial import _read,_write,_hash

E,A,T = H.E,H.A,H.J.C.H
ROOT = Path('artifacts/tt932_learning_history')
PLAN = ROOT/'protocol.json'
ROLES = ('carry','locked','cold','positive','negative','uniform')


def source():
    for n,key,count in [(775,'carry',24),(783,'transfer',24),(806,'TT786',24),(811,'carry',24),
            (856,'point',12),(859,'carry',18),(861,'game',24),(872,'carry',24),(892,'carry',24),
            (905,'carry',24)]:
        paths = sorted(ROOT.parent.glob(f'tt{n}_*/{key}-??.json.gz'))[:count]
        assert len(paths)==count
        yield n,paths


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists() or _hash(PLAN)==_hash(ROOT/'first-protocol.json')
    files = [ROOT/'first-protocol.json',Path(__file__),Path(E.M.__file__),Path(T.__file__),Path(A.__file__),H.PLAN]
    for n,paths in source():
        files.extend(paths)
    with H.context():
        files.extend(E.path('cold',i) for i in range(24))
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='After seeing first-half results, reconstruct timing '
        'from zero. First pass stopped at a discontinuity. Use actual '
        'TT775 carry and TT783 transfer, then the third TT806 block '
        'and subsequent updates in the carried lineage. Test filtering '
        'actual timing and selection updates to wins, faults or equal '
        'weight. Compare frozen TT892 and initially empty as well. '
        'Use recorded TT905 carry stream 0:24 in order, predict before '
        'feedback. Record movement changes separately from internal '
        'prediction changes. For the first differing cold decision of a '
        'game, check the matched physical arrival. Explain how the '
        'alternative memories would choose from the factual history, '
        'without assigning them outcomes on unobserved movements. '
        'No changes to qualification or continued play.',
        gate='Report exact state recreation and separate forecast quality '
        'from action influence. Neither imitation of the warm decisions '
        'nor lower forecast error confers additional streak credit.'))


def retain(role,y):
    return not ((role=='positive' and not y) or (role=='negative' and y))


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    now = process_time()
    start = _read(H.PLAN)['start']
    heads = {k:T.Clock(k) for k in ROLES}
    lessons = {k:[r for r in start['lessons'] if retain(k,r[2])] if k!='cold' else [] for k in ROLES}
    rows,states,changes = [],[],[]
    for n,paths in source():
        assess = n==905
        for i,f in enumerate(paths):
            z = _read(f)
            assert all(z['start'][k]==v for k,v in heads['carry'].state().items()),(f,'start')
            if assess:
                assert z['start']['lessons']==lessons['carry']
                with H.context():
                    cold,g = E.load('cold',i)
                    first = None if cold['donor']=='carry' else A.first(z,g)
                if first:
                    changes.append(first)
            for c in z['trace']:
                clock = c['clock']
                if clock is None:
                    continue
                x,y,paid = clock['x'],clock['target'],c['legal']
                if assess:
                    j,k = c['j'],c['k']
                    pt = z['points'][j]
                    v = pt['windows'][k]['ticks'][0]['x']
                    key = E.W.key(v) if E.W.cue(v) else None
                    modes,pred = {},{}
                    for role,m in heads.items():
                        estimate,use = m.predict(x)
                        wing = False
                        if key is not None:
                            route = E.M.Memory.choose(SimpleNamespace(role='carry',lessons=lessons[role]),key)
                            wing = route['use']
                            if role=='carry':
                                assert pt['credit'][k]['eligibility']['route']==route
                            if role!='locked' and retain(role,paid):
                                lessons[role].append([route['key'],int(pt['credit'][k]['eligibility']['route']['use']),int(paid)])
                        modes[role] = 'wing' if wing else 'slow' if use else 'ordinary'
                        pred[role] = estimate
                        if role=='carry':
                            assert (estimate,use)==(clock['pred'],clock['use'])
                    if first and first['j']==j and first['k']==k:
                        first.update(modes=modes,pred=pred,target=y)
                    rows.append(dict(i=i,j=j,k=k,modes=modes,pred=pred,target=y,paid=paid,left=key is not None))
                for role,m in heads.items():
                    if role==('locked' if assess else 'cold'):
                        continue
                    m.update(x,y,paid)
            assert all(z['end'][k]==v for k,v in heads['carry'].state().items()),(f,'end')
            if assess:
                assert z['end']['lessons']==lessons['carry']
        states.append(dict(n=n,files=len(paths),labels=heads['carry'].n.copy()))
        print(states[-1],flush=True)
    assert all(start[k]==v for k,v in heads['locked'].state().items())
    stats = {}
    for role,m in heads.items():
        delta = [r for r in rows if r['modes'][role]!=r['modes']['carry']]
        errors = [abs(r['target']-r['pred'][role]) for r in rows if r['target'] is not None]
        stats[role] = dict(labels=m.n,mae=float(np.mean(errors)),changed=len(delta),
              opened=sum(r['k']==r['j']==0 for r in delta),wing=sum(r['modes'][role]=='wing' for r in rows),
              slow=sum(r['modes'][role]=='slow' for r in rows))
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),states=states,rows=rows,changes=changes,stats=stats,
          cpu=process_time()-now))


if __name__=='__main__':
    globals()[sys.argv[1]]()
