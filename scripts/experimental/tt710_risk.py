"""Retrospective localization of errors with only the drive's public inputs."""
from pathlib import Path
import numpy as np

from . import tt710_drive_replication as V
from .tt4_transfer_trial import _read,_write,_hash

M = V.M


def study(root):
    summary = root/'summary.json'
    meta = _read(summary)['results']['drive']
    groups = {}
    for i,h in enumerate(meta['files']):
        f = root/f'drive-{i:02}.json.gz'
        assert _hash(f)==h
        game = _read(f)
        n = 0
        for pt in game['points']:
            for w,c in zip(pt['windows'],pt['credit'],strict=True):
                assert c['eligibility']['action']==1 and c['onset']==w['t']
                r,x,_,_,t = M.SCALE*np.array(c['eligibility']['context'])
                for k,flag in dict(all=True,rim=r>=.06,wide=abs(x)>.2,early=t<5.,late=t>8.,
                                   outside=r>=.06 or abs(x)>.2 or t<5. or t>8.).items():
                    if flag:
                        groups.setdefault(k,[]).append((int(not c['legal']),int(n==0)))
                n += 1
        assert n==game['returns']+1
    def stats(rows):
        loss,first = np.array(rows).T
        return dict(n=len(rows),faults=int(loss.sum()),openings=int(first.sum()),zeros=int(loss@first))
    result = {k:stats(rows) for k,rows in groups.items()}
    assert result['all']['n']==meta['offers'] and result['all']['zeros']==meta['zeros']
    return dict(summary=_hash(summary),groups=result)


if __name__=='__main__':
    panels = {root.name:study(root) for root in (M.ROOT,V.ROOT)}
    _write(V.ROOT/'risk.json',dict(script=_hash(Path(__file__)),panels=panels))
    print(panels)
