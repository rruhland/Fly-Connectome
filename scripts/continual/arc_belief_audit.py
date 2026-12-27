"""CL1660. Activation sensitivity and raw versus historically retained positions."""
import csv
import gzip
import json
from pathlib import Path
import subprocess

from . import arc_belief_score as study
from .arc_belief_score import ROOT, pins, view


def main():
    archive = ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(archive.read_bytes()))
    desk = {}
    marks = view.real(desk)
    assert desk==data['public']
    raw = list(csv.DictReader(subprocess.check_output(['git','show',view.lens.DESK]).decode().splitlines()))
    summary = {}
    for condition in ('even','locked','mixed','switch'):
        rows = data['rows'][condition]
        summary[condition] = []
        for group in range(4):
            selected = [r for j,r in enumerate(rows) if j//(len(rows)//4)!=group]
            out = study.score(selected)['later'][0]['mae']
            summary[condition].append([out[k][0] for k in ('reset','carry')])
    anchor = []
    for r in data['rows']['desk']:
        matches = [z for z in raw if int(z['id'])==r['seed']]
        i,_ = study.model.anchor(marks[r['seed']])
        row = matches[i]
        assert float(row['read_ms'])==r['at']
        keep = [m if int(a['retained']) else view.lens.Mark(m.frame,m.read,None,None)
                for a,m in zip(matches,marks[r['seed']],strict=True)]
        found = study.model.anchor(keep)
        anchor.append(dict(seed=r['seed'],at=r['at'],retained=int(row['retained']),
            ratio=float(row['ball_radius_ratio']),later=keep[found[0]].read if found else None))
    with (ROOT/'audit.json').open('x') as f:
        json.dump(dict(omit=summary,desk=anchor,public=desk,cpu=view.cpu.cpu(),
            pins=pins([archive,Path(__file__),Path(study.__file__),Path(study.model.__file__)])),f)
        f.write('\n')


if __name__=='__main__':
    main()
