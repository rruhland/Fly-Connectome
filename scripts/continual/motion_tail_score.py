"""CL820. Exact continuous replay and comparison with the unsmoothed clock."""
from hashlib import sha256
import json
from . import tool_update_score as previous, departure_clock, motion_tail as study


def group(g):
    return previous.group(g,study)


def grade(groups,waits):
    scores={k:previous.scoring.panel_score.summary(rs) for k,rs in groups.items()}
    effects=previous.contrasts(groups,'tail')
    s,b=scores['tail'],scores['departure']
    m,p=s['motion']['actual'],b['motion']['actual']
    a=effects['departure']
    motion=(m['jerk_per_speed']<=.90*p['jerk_per_speed'] and m['speed']>=.9*p['speed']
            and s['reversals_per_s']<=.9*b['reversals_per_s']
            and s['median_post_stop_deg']<=b['median_post_stop_deg'])
    better=lambda c:c['net']>=0 and c['triple']>=0 and c['net']+c['triple']>0
    behavior=(a['net']>=0 and a['triple']>=0 and s['active'][1]>=b['active'][1]
              and s['target_hits']>=b['target_hits'] and a['pair_losses']<=1 and not a['new_misses']
              and all(better(effects[k]) for k in study.ROLES[1:]) and not s['early']
              and not any(r['allowed'] or r['wrote'] for r in waits['tail']))
    return dict(scores=scores,effects=effects,behavior=behavior,motion=motion)


if __name__=='__main__':
    prior=json.loads((departure_clock.ROOT/'results.json').read_text())
    for g in range(4):
        p=departure_clock.path(g)
        assert sha256(p.read_bytes()).hexdigest()==prior['hashes'][str(p)]
    previous.report(study,group,grade,prior)
