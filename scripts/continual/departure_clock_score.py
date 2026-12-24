"""CL818. Compare deadlines on unaltered original flights and score changed actions."""
from statistics import mean,median
from . import tool_update_score as previous, departure_clock as study


def group(g):
    return previous.group(g,study)


def grade(groups,waits):
    scores={k:previous.scoring.panel_score.summary(rs) for k,rs in groups.items()}
    timing={}
    for role in study.ROLES:
        cues=[r['cue'] for r in groups[role] if r['cue'] and 'before' in r['cue']]
        timing[role]=dict(n=len(cues),original=mean(abs(c['before']) for c in cues),
                          revised=mean(abs(c['corrected']) for c in cues),
                          lead=median(1000*(c['rawTime']-c['at'])-c['before'] for c in cues),
                          earlier=sum(c['corrected']<c['before'] for c in cues),
                          improved=sum(abs(c['corrected'])<abs(c['before']) for c in cues))
    effects=previous.contrasts(groups,'departure')
    a=effects['carry']
    behavior=(a['net']>=3 and a['triple']>=2 and a['net']>max(a['pair_group']) and not a['seconds_lost']
              and a['pair_losses']<=1 and not a['new_misses']
              and all(effects[k]['net']>=2 and effects[k]['triple']>0 for k in study.ROLES[1:])
              and not scores['departure']['early'] and not any(r['allowed'] or r['wrote'] for r in waits['departure']))
    motion=previous.scoring.audit.movement(scores['departure'],scores['carry'])
    return dict(scores=scores,timing=timing,effects=effects,behavior=behavior,motion=motion)


if __name__=='__main__':
    previous.report(study,group,grade)
