"""CL2091. Reissue each ordered joint write without the native court and check the lessons."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

from . import rally_action91_transfer as later
from .rally_action91_transfer import ROOT,first,review,trial,player

OUTPUT = ROOT/'reissue.json'


def reissue(setup, sample, movement, eye, inverse, delayed):
    maps,_,_,arm,limits = setup
    step,lo,hi = limits
    actor = player.Stroke(maps,eye,inverse,arm,limits,sample['f'],sample['prev'],sample['last'],
                          late=delayed)
    ref = np.asarray(sample['ref'][0])
    n = min(46,len(movement['q']))
    rates,references = [],[]
    for k in range(n):
        references.append(ref)
        x = sample['frames'][k] if k<=player.K else None
        base = sample['first'][k] if k<player.K else None
        u = actor.step(x,movement['q'][k],ref,base)
        rates.append(u)
        ref = np.clip(ref+step*u,lo,hi)
    np.testing.assert_allclose(rates,movement['tape'][:n],rtol=0.,atol=1.e-9)
    np.testing.assert_allclose(references,movement['ref'],rtol=0.,atol=1.e-9)
    return n


def windows(panel, files):
    """Read ordered public requests independently of native cut times and contacts."""
    if panel in review.ROLES:
        folder,label = review.FIELD,panel
    else:
        local,label = trial.PANELS[panel]
        folder = ROOT.parent/local
    for i in range(24):
        source = folder/f'{label}-{i}.json.gz'
        files.add(source)
        game = first.history.read(source)['game']
        routes = {v['cue']:v.get('branch') for v in game['trials'] if 'cue' in v}
        start = 0
        for point,p in enumerate(game['points']):
            stop = start+len(p['obs'])
            req = [r for r in game['requests'] if start<=r['tick']<stop]
            for j,r in enumerate(req):
                t = r['tick']-start
                branch = routes.get(r['tick'])
                if branch not in ('wide','rejoin'):
                    continue
                n = min(46,r.get('recovery',r['tick']+46)-r['tick'])
                a = p['obs'][t:t+n]
                signals = dict(f=r['choice']['f'],prev=p['obs'][t-1][2],last=p['actions'][t-1][:5],
                    frames=[v[1] for v in a],first=np.array(p['actions'][t:t+4])[:,:5],
                    q=np.array([v[2][:5] for v in a]),ref=np.array([v[3][:5] for v in a]))
                yield dict(index=[i,point,j],branch=branch,public=signals,
                           won=p['placements']['delivered'][j]['near_landed'])
            start=stop


def verify(source,panels,files,transfer):
    data = first.old.verify(source)
    cases = {(r['sample']['panel'],*r['sample']['index']):r for r in data['rows']}
    lessons_by_key = cases.copy()
    if transfer:
        lessons_by_key = {tuple(l['key']):l for l in data['lessons']}
    setup = first.ingredients(files)
    frozen = setup[1:3]
    report = {}
    for panel in panels:
        warm = deepcopy(frozen)
        game = None
        moves = shots = writes = lessons = 0
        gained = [0,0]
        for s in windows(panel, files):
            key = (panel,*s['index'])
            if game!=key[1]:
                game=key[1]
                reset=deepcopy(frozen)
            signals=s['public']
            expected=lessons_by_key.pop(key)
            counts=[m.n for m in warm]
            if transfer:
                counts += [m.n for m in reset]
            assert expected['before']==counts
            if not transfer or s['branch']=='wide':
                r=cases.pop(key)
                assert r['before']==counts
                shots+=1
                for role,v in r['values'].items():
                    if role=='archive':
                        continue
                    use={'carry':warm,'late':warm,'reset':reset,'frozen':frozen}[role]
                    writes += reissue(setup,signals,v,*use,transfer or role=='late')
                    moves+=1
            obs=player.vision.Observation(signals['f'])
            for x in signals['frames']:
                obs.read(x)
            added = expected['writes' if transfer else 'added']
            for eye,lag in ([warm,reset] if transfer else [warm]):
                assert added == [obs.teach(eye),lag.update(signals['q'],signals['ref'])]
            gained[int(s['won'])]+=added[1]
            lessons+=int(added[0])
        report[panel]=dict(shots=shots,moves=moves,issued=writes,eye=lessons,
                           after_loss=gained[0],after_award=gained[1])
        print(panel,report[panel],flush=True)
    assert not cases and not lessons_by_key
    return report


def run():
    files = first.train.FILES|{Path(__file__),Path(later.__file__),Path(first.__file__),
                               first.DEVELOP,later.OUTPUT}
    prior = verify(first.DEVELOP,('reuse','later'),files,False)
    field = verify(later.OUTPUT,review.ROLES,files,True)
    trial.save(OUTPUT,files,development=prior,transfer=field)


if __name__=='__main__':
    sys.setrecursionlimit(8500)
    run()
