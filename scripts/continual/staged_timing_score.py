"""CL1479. Compare the first differing actions and check the timing of each revision."""
from pathlib import Path
from math import dist
import sys
from time import process_time
from unittest.mock import patch
from . import staged_timing as trial, motion_onset_score as onset
from .motion_onset_score import prior,stream


def debit(mode,cam,queue,lag,k):
    if k==0 and mode!='retain':
        return cam
    return cam+dict(fixed=2,reflect=4-lag).get(mode,lag)


def first_landing(point,tick):
    # The initial serve also generates a side-one legal_return event.
    # Count only a return after our cue and verify the independent leg grade.
    hit = next((e['ball'] for e in point['events']
                if e['kind']=='legal_return' and e['side']==1 and e['step']>tick),None)
    assert (hit is not None)==point['placements']['delivered'][0]['near_landed']
    return hit


def first_action(g,h,delay):
    a,b = g['points'][0],h['points'][0]
    tick = g['requests'][0]['tick']
    assert tick==h['requests'][0]['tick']
    i = next((i for i,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y),None)
    n = i+1 if i is not None else min(len(a['obs']),len(b['obs']))
    assert a['obs'][:n]==b['obs'][:n]
    left,right = first_landing(a,tick),first_landing(b,tick)
    return dict(first_legal=[left is not None,right is not None],
                landing_separation=dist(left,right) if left and right else None,
                optical_action=[g['requests'][0]['revision']['changed'],h['requests'][0]['revision']['changed']],
                tick=tick,applied=i,issued_from_cue=i-tick-delay if i is not None else None,
                opening_gain=[g['requests'][0]['revision']['gain'],h['requests'][0]['revision']['gain']])


def main():
    start = process_time()
    files = stream.sources()|{Path(__file__),Path(trial.__file__),Path(trial.onset.__file__),
                              Path(onset.__file__),trial.onset.ROOT/'results.json'}
    stats,details,cpu = {},{},0.
    schedule = trial.SCHEDULE
    with (patch.multiple(trial.stream,OFFSET=trial.OFFSET,SCHEDULE=schedule),
          patch.multiple(trial.onset,MODES=trial.MODES,Player=trial.Player)):
        for i,mode in enumerate(trial.MODES):
            games,c = prior.read(trial.ROOT,mode,i,files,len(schedule))
            cpu += c
            s = stats[mode] = prior.notes(games,[lag for lag,_ in schedule])
            assert s['ids']==stream.roster()
            rows = onset.audit(games,mode,trial.MODES[:3],debit)
            d = details[mode] = stream.summary(s,rows,schedule)
            if mode=='local':
                local = games
            else:
                d['differences'] = [first_action(a,b,delay)
                                    for a,b,(_,delay) in zip(local,games,schedule,strict=True)]
                for diff in d['differences']:
                    offset = diff['issued_from_cue']
                    if offset is not None:
                        assert offset>=(0 if mode=='retain' else 4)
            print(mode,s['scores'],s['total'],d['cue'],d['revision'],flush=True)
    pairs = {k:prior.compare(stats['local'],v) for k,v in stats.items() if k!='local'}
    pairs['persistence'] = prior.compare(stats['retain'],stats['local'])
    prior.save(trial.ROOT,files,cpu+process_time()-start,stats=stats,details=details,comparisons=pairs)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main()
