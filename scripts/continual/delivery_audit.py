"""CL213. Audit recorded physical opponent deliveries and native movement coverage."""
from collections import Counter
from math import dist, atan2, degrees
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import far_cue as cue, wide_capture, exit_capture, impact_contrast
from .far_cue import _read, _write, digest

ROOT = Path('artifacts/cl213_delivery_audit')
SCALES = dict(x=.24, depth=.25, pace=.90, angle=15., rise=1.)


def entries(files):
    for src,n in ((wide_capture,3),(exit_capture,2)):
        files.update(root/'results.json' for root in src.SOURCES[:n])
        for panel in range(n):
            for slot in range(4):
                for i in range(4):
                    path = src.source(panel,slot,i)
                    files.add(path)
                    yield 'prior',path,_read(path)
    for role,source in zip(('arc','pan','central_pair','pan_pair'),(
            ('cl152_arc_games','stock'),cue.SOURCES[1],cue.SOURCES[0],cue.SOURCES[2]),strict=True):
        for _,path,g in cue.entries(*source,files):
            yield role,path,g


def check(req,d,sep):
    note = req.get('preview') or {}
    alt = req.get('wide_defense') or {}
    proof = note.get('reach_certificate')
    if proof:
        v,w = note['predicted_departure'],note['predicted_departure_spin']
        bounce = proof.get('predicted_bounce')
    elif alt.get('proof'):
        proof = alt['proof']
        _,v,w = alt['departure']
        bounce = alt['hit']
    elif 'support' in req.get('defense',{}):
        fix = req['defense']
        proof = dict(atlas='TT256',**fix['support'])
        v,w = fix['predicted_departure'],fix['predicted_departure_spin']
        bounce = fix['native_forecast_bounce']
    else:
        return dict(atlas='missing')
    assert proof['inward_mps']>0
    return dict(atlas=proof['atlas'],radius=proof.get('radial_m'),phase=proof.get('phase_difference_s'),
                dv=dist(v,sep['velocity']),dw=dist(w,sep['spin']),
                db=dist(bounce,d['near_bounce']['location']) if bounce is not None else None)


def separation(p,collider,hit):
    s = next(e for e in p['events'] if e.get('collider')==collider and
             e['kind']=='separation' and e['time']>=hit['time'])
    assert s['time']-hit['time']<=.05
    return s


def transition(d,prev):
    change = {k:abs(d[k]-prev[k])>=v for k,v in SCALES.items()}
    multi = sum(change.values())>=2
    return dict(**change,multi=multi,repeated=multi and prev.get('multi',False),
                spin=dist(d['spin'],prev['spin'])>=20)


def point(p,flight):
    prev = None
    for k,(d,c,w) in enumerate(zip(p['placements']['delivered'],p['credit'],p['windows'],strict=True)):
        b = d['near_bounce']
        s = separation(p,'table',b)
        vx,vy,vz = s['velocity']
        v = dict(x=b['ball'][0],depth=-b['ball'][1],pace=-vy,angle=degrees(atan2(vx,-vy)),
                 rise=vz,spin=s['spin'])
        if k:
            assert p['credit'][k-1]['legal']
            req = p['placements']['requested'][d['leg']]
            assert req['leg']==k
            sep = separation(p,'rival_racket',d['far_contact'])
            change = transition(v,prev)
            v['multi'] = change['multi']
            note = req.get('preview') or {}
            low = req.get('low')
            forecast = flight(w['ticks'][0]['x'])
            yield dict(launch=p['card']['id'],leg=k,v=v,change=change,paid=c['legal'],
                       touch=d.get('near_contact') is not None,choice=req['selected_index'],
                       sector=req['selected_sector'],request=req.get('family','unspecified'),
                       preview=note.get('family','other'),check=check(req,d,sep),
                       low=('selected' if low.get('selected') else 'fallback') if low else 'none',
                       high=bool(forecast[1]>=1.10),wide=bool(abs(forecast[0])>=.16),
                       deep=v['depth']>=1.10,onset=forecast.tolist())
        prev = v


def game(g,flight):
    assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
    total = 0
    rows = []
    for j,p in enumerate(g['points']):
        miss = p['reason']=='opponent_miss'
        assert (j==len(g['points'])-1)==(p['reason']=='arm_fault')
        if p['reason']=='no_playable_feed':
            assert not p['credit']
        else:
            assert miss or p['reason']=='arm_fault'
        assert total==p['opening_count']
        earned = list(point(p,flight))
        assert sum(c['legal'] for c in p['credit'])==len(earned)+int(miss)
        total += len(earned)+int(miss)
        assert total==p['closing_count']
        rows.extend(earned)
    assert total==g['returns']
    return rows


def summary(rows,starts):
    def grade(sub):
        return [len(sub),sum(r['touch'] for r in sub),sum(r['paid'] for r in sub)]
    def groups(k):
        return {str(a):grade([r for r in rows if r[k]==a]) for a in sorted(set(r[k] for r in rows))}
    def maxerr(k):
        errors = [r['check'][k] for r in rows if r['check'].get(k) is not None]
        return [len(errors),max(errors,default=None)]
    ranges = {k:np.quantile([r['v'][k] for r in rows],[0,.1,.5,.9,1]).tolist() for k in SCALES}
    return dict(starts=len(starts),opportunities=sum(starts),earned=grade(rows),
                changes={k:grade([r for r in rows if r['change'][k]]) for k in rows[0]['change']},
                consecutive_possible=sum(r['leg']>1 for r in rows),ranges=ranges,
                errors={k:maxerr(k) for k in ('dv','dw','db')},
                atlas=dict(Counter(r['check']['atlas'] for r in rows)),
                groups={k:groups(k) for k in ('choice','sector','request','preview','low','high','wide','deep')})


def coverage(rows,b,m):
    by_key = {(r['launch'],r['leg']):r for r in rows}
    ordered = [by_key[k] for k in zip(b['launch'],b['leg'],strict=True)]
    assert len(ordered)==len(by_key)==len(rows)
    np.testing.assert_allclose(b['onset'],[r['onset'] for r in ordered],atol=1e-10,rtol=0.)
    for i,r in enumerate(ordered):
        out = m['outcome'][i]
        r.update(index=i,contact=bool((m['approach'][i,:,18]==1).any()),
                 possible=bool(out[:,0].any()),stable=bool(out.all(1).any()))
    def groups(sub):
        def grade(group):
            return [len(group)]+[sum(r[k] for r in group) for k in ('paid','contact','possible','stable')]
        result = dict(all=grade(sub))
        for k in ('high','wide','deep'):
            result[k] = grade([r for r in sub if r[k]])
        for k in sub[0]['change']:
            result['change_'+k] = grade([r for r in sub if r['change'][k]])
        for a in set(r['check']['atlas'] for r in sub):
            result[a] = grade([r for r in sub if r['check']['atlas']==a])
        return result
    return [groups(ordered[:103]),groups(ordered[103:])]


def run():
    start = process_time()
    from scripts.experimental import tt1730_approach_history as opt
    _,b,m,files = impact_contrast.load()
    files.update(Path(q.__file__) for q in (opt,cue,wide_capture,exit_capture))
    files.update([ROOT/'PROTOCOL.md',Path(__file__)])
    rows,starts,feeds = {},{},Counter()
    for role,path,g in entries(files):
        feeds[role] += sum(p['reason']=='no_playable_feed' for p in g['points'])
        key = g['points'][0]['card']['id']
        assert key not in starts.setdefault(role,{})
        starts[role][key] = g['returns']
        rows.setdefault(role,[]).extend(game(g,opt.flight))
    assert starts['arc'].keys()==starts['central_pair'].keys()
    assert starts['pan'].keys()==starts['pan_pair'].keys()
    assert len(set(starts['prior'])|set(starts['arc'])|set(starts['pan']))==144
    rows['main'] = rows['prior']+rows['arc']+rows['pan']
    starts['main'] = starts['prior']|starts['arc']|starts['pan']
    stats = {k:summary(v,list(starts[k].values())) for k,v in rows.items()}
    cov = coverage(rows['prior']+rows['arc'],b,m)
    del rows['main'],starts['main']
    pins = {str(f.resolve().relative_to(Path.cwd())):digest(f) for f in sorted(map(Path,files))}
    _write(ROOT/'results.json',dict(pins=pins,rows=rows,starts=starts,feeds=dict(feeds),stats=stats,coverage=cov,
                                    cpu=process_time()-start))
    print(stats['main'],cov)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    run()
