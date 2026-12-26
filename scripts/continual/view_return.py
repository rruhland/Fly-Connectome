"""CL1285. Can a stationary view identify which image mapping to update?"""
from pathlib import Path
import json
from time import process_time
import numpy as np
from . import face_gap_score as score
from .face_gap_score import gap, source

ROOT = Path('artifacts/cl1285_view_return')


class Views(gap.Session):
    def __init__(self, prior):
        super().__init__(prior)
        self.views = []
        self.selected = None

    def models(self, origin):
        memory = super().models(origin)
        match = [(np.linalg.norm(c-origin), i) for i, (c, _) in enumerate(self.views)]
        if not match or min(match)[0] > 10:
            self.selected = len(self.views)
            self.views.append((origin.copy(), gap.Map(self.prior)))
        else:
            self.selected = min(match)[1]
        memory['view'] = self.views[self.selected][1]
        return memory


def switch(history, prior, g):
    student = Views(prior)
    separate = [gap.Session(prior) for _ in history]
    owners = {}
    records = []
    for segment in range(4):
        i = segment % 2
        start = 4*(segment//2)
        for j, (seed, data) in enumerate(history[i][start:start+4]):
            mask = gap.gap(j)
            d = student.drop(data, mask)
            # Independent replay. The assignment above sees neither the segment nor the source.
            oracle = separate[i].drop(data, mask)
            for event, control in zip(d['events'], oracle['events'], strict=True):
                if event['estimate']:
                    event['estimate']['separate'] = control['estimate']['online']
            assigned = student.selected if 'origin' in d else None
            previous = owners.setdefault(assigned, i) if assigned is not None else None
            records.append(dict(group=g, segment=segment, j=j, seed=seed, view=assigned,
                                source=i, mixed=previous is not None and i!=previous, **d))
    return records


def summary(records):
    later = [r for r in records if r['segment']>=2]
    return dict(first=score.measure([r for r in later if r['j']==0]), later=score.measure(later),
                mixed=sum(d['mixed'] for d in records),
                by_segment=[score.measure([r for r in records if r['segment']==s]) for s in range(4)],
                per_pair=[score.measure([d for d in later if d['group']==g]) for g in range(4)])


def main():
    start = process_time()
    original = score.ROOT/'results.json'
    files = {Path(__file__), ROOT/'PROTOCOL.md', original, *map(Path,json.loads(original.read_text())['pins'])}
    prior = np.array(json.loads(gap.PRIOR.read_text()))
    histories = [list(source.panel(p, files)) for p in source.PANELS]
    stationary = {}
    for panel, cases in zip(source.PANELS, histories, strict=True):
        rows = []
        for g, history in enumerate(cases):
            rows += score.evaluate(history, Views(prior), g)
        stationary[panel[0]] = score.panel(rows)
    results = {}
    for x,y in [(0,1),(1,3)]:
        rows = []
        for g in range(4):
            rows += switch([histories[x][g], histories[y][g]], prior, g)
        s = summary(rows)
        results[f'{x}-{y}'] = dict(stats=s, rows=rows)
        print(x, y, s['mixed'], s['later']['mean'])
    score.save(ROOT, files, start, stationary=stationary, switched=results)


if __name__=='__main__':
    main()
