"""CL1477. Reconstruct estimates and outcomes across timing changes."""
from pathlib import Path
import sys
from time import process_time
from . import queue_change as trial, timed_intercept_score as earlier
from .timed_intercept_score import prior


def segments(scores,delays):
    assert len(scores)==len(delays)>0
    starts = [0]+[j for j in range(1,len(delays)) if delays[j]!=delays[j-1]]
    stops = starts[1:]+[len(scores)]
    return dict(totals=[sum(scores[j:k]) for j,k in zip(starts,stops,strict=True)],
                transitions=[scores[j] for j in starts[1:]],initial=[scores[j] for j in starts])


def summary(s,rows,delays):
    out = segments(s['scores'],delays)
    out['decisions'] = rows
    for phase,name in [(0,'cue'),(4,'revision')]:
        sub = [r for r in rows if r[2]==phase]
        assert len(sub)==s['strokes']
        out[name] = dict(exact=sum(r[3]==r[4] for r in sub),
                         over=sum(r[4]>r[3] for r in sub),
                         under=sum(r[4]<r[3] for r in sub),
                         first=[next(r[4] for r in sub if r[0]==i) for i in range(len(delays))])
    return out


def roster():
    deck = prior._read(trial.bench.prior.DECK)['deck']['assessment']
    return [r['id'] for r in deck[trial.OFFSET:trial.OFFSET+len(trial.SCHEDULE)]]


def sources():
    return prior.sources()|{Path(__file__),Path(trial.__file__),Path(earlier.__file__),
                            Path(trial.timed.__file__),earlier.ROOT/'results.json'}


def main():
    start = process_time()
    files = sources()
    stats,details,cpu = {},{},0.
    for i,mode in enumerate(trial.timed.MODES):
        games,c = prior.read(trial.ROOT,mode,i,files,len(trial.SCHEDULE))
        cpu += c
        s = stats[mode] = prior.notes(games,[lag for lag,_ in trial.SCHEDULE])
        assert s['ids']==roster()
        rows = earlier.decisions(games,mode,trial.SCHEDULE)
        d = details[mode] = summary(s,rows,trial.SCHEDULE)
        print(mode,s['scores'],s['total'],d['cue'],d['revision'],flush=True)
    pairs = {k:prior.compare(stats['carry'],v) for k,v in stats.items() if k!='carry'}
    prior.save(trial.ROOT,files,cpu+process_time()-start,stats=stats,details=details,comparisons=pairs)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    main()
