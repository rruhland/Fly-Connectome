"""CL1069. Compare complete games, recovery offsets and motion quality."""
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import encoder_anchor as run,reference_drift as drift,intercept_body_score as review
from .encoder_anchor import ROOT,ROLES,prior
from .response_persistence import ORDER,ALLOCATION,source,strength,worker


def compare(a,b,games,ref,traces,controls):
    c = review.contrast(a,b,games,ref)
    first = c['rows']
    for i,r in enumerate(first):
        changed = next(((j,t) for j,(x,y) in enumerate(zip(games[i]['points'],ref[i]['points']))
                        for t,(u,v) in enumerate(zip(x['actions'],y['actions'])) if u!=v),None)
        r['first_exact'] = changed
        if changed is None:
            assert r['delta']==0
            continue
        point,tick = changed
        p,q = games[i]['points'][point],ref[i]['points'][point]
        assert p['obs'][:tick+1]==q['obs'][:tick+1]
        offset = sum(len(s['obs']) for s in games[i]['points'][:point])
        req = [s for s in games[i]['requests'] if offset<=s['tick']<tick+offset]
        if not traces[i][point][tick][-1]:
            # The two arms may already have different memory because their
            # previous games differed, even on the next game's first command.
            assert any(v['first_exact'] is not None for v in first[:i])
            r['downstream'] = True
            continue
        assert controls[i][point][tick][-1]
        assert req and req[-1]['recovery']<=tick+offset
        positions = run.live.base.encoder([o[2][run.PITCH] for o in p['obs'][tick-11:tick+1]])
        assert len(positions)==12 and np.ptp(positions,axis=0).max()<np.deg2rad(.1)
        assert max(abs(positions[-1]-run.live.base.encoder(p['obs'][0][2][run.PITCH])))>np.deg2rad(1.)
        leg = len(req)
        def next_cue(g,v):
            request = [s for s in g['requests'] if offset<=s['tick']<offset+len(v['obs'])]
            if len(request)<=leg:
                return None
            t = request[leg]['tick']-offset
            error = abs(np.rad2deg(np.subtract(v['obs'][t][2],v['obs'][0][3])))
            return dict(t=t,window=t-tick,error=float(max(error)),
                        won=v['placements']['delivered'][leg]['near_landed'])
        new,old = next_cue(games[i],p),next_cue(ref[i],q)
        same = bool(new and old and new['t']==old['t'] and p['obs'][new['t']][1]==q['obs'][old['t']][1])
        r['next'] = dict(same=same,new=new,old=old)
    x,y = a['drift'],b['drift']
    checks = dict(fewer=x['off']*y['n']<y['off']*x['n'],total=c['delta']>=0,
                  median=a['median']>=b['median'],zeros=a['zeros']<=b['zeros'],
                  jerk=a['play']['speed_jerk_ratio'][1]<=b['play']['speed_jerk_ratio'][1],
                  omit=c['without_best']>=0)
    c.update(checks=checks,passed=all(checks.values()))
    return c


def contrasts(stats,games,records):
    traces = {}
    for i,k in enumerate(ROLES):
        d = worker._read(ROOT/k/f'live-{i}.json.gz')
        traces[k] = d['traces']
        if k in ('current','recent'):
            old = worker._read(prior.ROOT/k/f'live-{prior.ROLES.index(k)}.json.gz')
            assert old['traces']==d['traces']
            for p,q in zip(old['games'],d['games'],strict=True):
                assert p['returns']==q['returns'] and p['requests']==q['requests']
        r = list(drift.rows(d))
        stats[k]['drift'] = drift.grade(r)
        stats[k]['cues'] = r
    return {a+'_'+b:compare(stats[a],stats[b],games[a],games[b],traces[a],traces[b])
            for a,b in [('anchored','current'),('remembered','recent')]}


if __name__=='__main__':
    files = {Path(__file__),Path(run.__file__),Path(drift.__file__),Path(prior.__file__),
             Path(run.live.base.__file__)}
    files.update(prior.ROOT/k/f'live-{prior.ROLES.index(k)}.json.gz' for k in ('recent','current'))
    with patch.object(review.prior,'ORDER',ORDER),patch.object(source,'strength',strength):
        review.score(ROOT,ROLES,ALLOCATION,contrasts,files)
