"""CL1757. Audit carried information and actual optical forecast errors."""
from copy import deepcopy
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import prefix_calibration as policy, track_age_screen as source, track_age_native as parent
from .prefix_calibration import ROOT, optical, learn, describe, commit

SCREEN = ROOT/'screen.json'
PANELS = {
    930:source.SOURCE,
    914:Path('artifacts/cl914_stroke_replication/carry/live-0.json.gz'),
    1102:Path('artifacts/cl1102_inward_play/original/live-0.json.gz'),
}
ROLES = ('full','prefix','reset','zero','unit')


def earlier():
    entries = parent.read(parent.PATH)
    archive = source.games()
    result = {'early':[], 'omit':[]}
    for row in entries['rows']:
        i = row['i']
        assert len(result[row['role']])==i
        game = archive[i] if row['source']=='ordinary' else entries['branches'][row['source']]
        result[row['role']].append(game)
    return result


def evaluate(games,original=False):
    all_data = optical.Gain()
    protected = optical.Gain()
    samples = kept = missing = 0
    blocks,decisions = [],[]
    for i,g in enumerate(games):
        assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
        live = deepcopy(protected)
        fresh = optical.Gain()
        count,cut = 0,None
        observations = [o[1] for p in g['points'] for o in p['obs']]
        for j,r in enumerate(g['requests'],1):
            k = r['tick']
            v = r['revision']
            f = np.array(r['choice']['f'])
            if original:
                assert all_data.read()==v['gain']
            if v['length']<=optical.K and cut is None:
                cut = j
            if 'later' not in v:
                missing += 1
                continue
            t = v['learned_at']
            at,y = optical.cam.measurement(observations[k:k+t+1])
            assert at==t and at>optical.K and np.array_equal(y,v['later'])
            d,w = optical.change(observations[k],observations[k+optical.K])
            assert np.array_equal(d,v['delta']) and w==v['weight']
            if v['length']<=optical.K:
                values = dict(full=all_data.read(),prefix=live.read(),reset=fresh.read(),zero=0.,unit=1.)
                forecasts = {key:f+gain*(w*d) for key,gain in values.items()}
                error = {key:float(np.mean(abs(a[:3]-y[:3])/optical.SCALE))
                         for key,a in forecasts.items()}
                decisions.append(dict(i=i,leg=j,length=v['length'],gains=values,error=error,
                    changed={key:not np.array_equal(forecasts['prefix'],a) for key,a in forecasts.items()}))
            count += learn(live,r)
            learn(fresh,r)
            samples += learn(all_data,r)
        live_samples = kept+count
        protected,kept = commit(protected,kept,g['requests'])
        blocks.append(dict(i=i,cut=cut,seen=count,all=describe(all_data,samples),
                           kept=describe(protected,kept),live=describe(live,live_samples)))
    assert decisions
    scores = {}
    for key in ROLES:
        errors = [r['error'][key] for r in decisions]
        scores[key] = dict(first=errors[0],first_five=float(np.mean(errors[:5])),mean=float(np.mean(errors)),
                           changed=sum(r['changed'][key] for r in decisions))
    return dict(games=len(games),labels=samples,kept=kept,missing=missing,opportunities=len(decisions),
                affected_games=len({r['i'] for r in decisions}),
                weight=(protected.norm-1)/(all_data.norm-1),blocks=blocks,decisions=decisions,scores=scores)


def main():
    protocol = ROOT/'PROTOCOL.md'
    assert source.digest(protocol)==policy.LOCK
    paths = [protocol,parent.PATH,*PANELS.values(),Path(__file__),Path(policy.__file__),
             Path(source.__file__),Path(parent.__file__),Path(optical.__file__),Path(optical.cam.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):source.digest(p) for p in paths}
    panels = {k:evaluate(parent.read(path)['games'],True) for k,path in PANELS.items()}
    paired = {role:evaluate(games) for role,games in earlier().items()}
    a,b = [x['blocks'] for x in paired.values()]
    same = [r['kept']==s['kept'] for r,s in zip(a,b,strict=True)]
    x = panels[930]
    e = x['scores']
    advance = (all(same) and x['kept']>=x['labels']/2 and e['prefix']['mean']<e['reset']['mean']
               and e['prefix']['mean']<=1.25*e['full']['mean'])
    for k,panel in panels.items():
        print(k,panel['kept'],panel['labels'],panel['weight'],panel['scores'])
    print('equal',same,'advance',advance)
    with SCREEN.open('x') as out:
        json.dump(dict(pins=pins,panels=panels,paired=paired,equal=same,advance=advance),out,
                  allow_nan=False,separators=(',',':'))
        out.write('\n')
    print(process_time())


if __name__=='__main__':
    main()
