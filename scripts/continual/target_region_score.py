"""CL825. Audit decisions and the shared history before the angle changes."""
from hashlib import sha256
import json
from . import tool_update_score as previous, departure_clock, target_region as study


def exposure(r,a):
    assert a['seed']==r['seed'] and a['role']=='departure'
    for x,y in zip(r['contacts'][:2],a['contacts'][:2],strict=True):
        assert {k:v for k,v in x.items() if k!='rise'}=={k:v for k,v in y.items() if k!='rise'}
    total=lower=upper=0
    first=None
    for x,y in zip(r['trace'],a['trace'],strict=True):
        note=x['readout'] or {}
        if 'region' in note:
            p=note['region']
            assert x['obs']['shaft'] and p['lo']<=note['aim']<=p['hi']
            assert x['effect']['n']>=2 or x['effect']['n']==1 and x['effect']['cue']
            total+=1
            lower+=int(p['free']<=p['lo'])
            upper+=int(p['free']>=p['hi'])
        if first is None:
            assert x['measured']==y['measured']
            if x['issued']!=y['issued']:
                assert 'region' in note
                first=x['i']
    return dict(eligible=total,lower=lower,upper=upper,first=first)


def group(g):
    out,waits,hashes,cpu=previous.group(g,study)
    path=departure_clock.path(g)
    expected=json.loads((departure_clock.ROOT/'results.json').read_text())['hashes']
    assert sha256(path.read_bytes()).hexdigest()==expected[str(path)]
    refs=[x for x in previous.sim.play.read(path) if x['role']=='departure']
    records=iter(out['region'])
    for r,a in zip(previous.sim.play.read(study.path(g)),refs,strict=True):
        change=exposure(r,a)
        if r['level'] is not None:
            v=next(records)
            assert v['seed']==r['seed']
            v['region']=change
        else:
            assert change['first'] is None and not change['eligible']
    assert next(records,None) is None
    return out,waits,hashes,cpu


def grade(groups,waits):
    scores={k:previous.scoring.panel_score.summary(rs) for k,rs in groups.items()}
    effects=previous.contrasts(groups,'region')
    s,b=scores['region'],scores['departure']
    m,p=s['motion']['actual'],b['motion']['actual']
    a=effects['departure']
    motion=(m['jerk_per_speed']<=1.10*p['jerk_per_speed'] and m['speed']>=.9*p['speed']
            and s['reversals_per_s']<=1.1*b['reversals_per_s']
            and s['median_post_stop_deg']<=1.1*b['median_post_stop_deg'])
    behavior=(a['net']>=2 and a['triple']>=2 and s['active'][1]>=b['active'][1]
              and s['target_hits']>=b['target_hits'] and a['pair_losses']<=1 and not a['new_misses']
              and a['net']>max(a['pair_group']) and s['ends'].get('edge',0)<=b['ends'].get('edge',0)
              and not s['early'] and not any(r['allowed'] or r['wrote'] for r in waits['region']))
    return dict(scores=scores,effects=effects,behavior=behavior,motion=motion)


if __name__=='__main__':
    prior=json.loads((departure_clock.ROOT/'results.json').read_text())
    previous.report(study,group,grade,prior)
