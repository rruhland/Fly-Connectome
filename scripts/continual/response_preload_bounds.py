"""CL1519. Where a hard position ceiling truncates requested velocity."""
import json
from pathlib import Path
import numpy as np
from . import response_preload_play_score as score
from .response_preload_play_score import job,audit,MODES,ROOT


def count(row):
    pitch = np.array([t['issued'][1:4] for t in row['trace']])/audit.STEP
    origin = np.array(row['prefix']['origin'][1:4])/audit.STEP
    step = np.diff(pitch,axis=0,prepend=origin[None])
    change = abs(np.diff(step,axis=0,prepend=np.zeros((1,3))))
    assert max(abs(pitch).max(),abs(pitch-origin).max())<=34
    assert abs(step).max()<=8
    events = []
    for j in sorted(audit.interval(row)):
        bound = 7 if row['trace'][j]['choice']['period'] is None else 4
        axes = np.flatnonzero(change[j]>bound)
        if not len(axes):
            continue
        clipped = (abs(pitch[j])==34)|(abs(pitch[j]-origin)==34)
        assert clipped[axes].all()
        events.append(dict(read=row['trace'][j]['i'],limit=bound,axes=axes.tolist(),delta=change[j].tolist()))
    return events


def main():
    files = [Path(__file__),Path(score.__file__),ROOT/'results.json']
    results = {}
    for mode in MODES:
        rows = {}
        for g in range(4):
            files.append(job.path(g,mode))
            for row in score.read(g,mode):
                events = count(row)
                if events:
                    rows[row['seed']] = events
        results[mode] = dict(affected=len(rows),ticks=sum(map(len,rows.values())),events=rows)
        print(mode,len(rows),results[mode]['ticks'])
    with (ROOT/'bounds.json').open('x') as f:
        json.dump(dict(results=results,pins=job.fit.src.pins(files),cpu=job.base.cpu()),f)
        f.write('\n')


if __name__=='__main__':
    main()
