"""CL900. Visual support vetoes in new simulated release and carry histories."""
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from . import support_history as prior, separation_panel as panel, scene_vertical as scene
from . import identity_gap, separation

ROOT = Path('artifacts/cl900_support_relock')
KINDS = ('drop', 'abort', 'carry', 'gravity', 'hidden')


def decisions(rows):
    v = prior.decide(rows)
    start = 0
    for i, row in enumerate(rows):
        if row['lock']:
            start = i
        if row['gate']['verified']:
            break
    epoch = prior.decide(rows[start:])
    return dict(original=v['read'], retained=v['read'] if v['kept'] else None,
                relock=epoch['read'] if epoch['kept'] else None)


def trial(i, kind, model):
    seed = i+90001
    mode = ('roll', 'slow')[(i+i//4)%2]
    with scene.view(i%4, seed, (-10., 10., 14., -14.)):
        rig, sensor = scene.sim.motor.prior.rig_for(mode, True)
        offer = panel.Offer(seed, kind)
        offer.rig = rig
        images = separation.Images(rig, sensor, seed, model)
        actor, history = identity_gap.Identity(), []
        for j in range(-15, 28 if kind == 'abort' else 15):
            for row, wrist in images.read(j/30, offer.sample):
                before = actor.gap.lock
                gate = actor.observe(row, wrist, j/30)
                history.append(dict(gate=gate, lock=before is not actor.gap.lock))
    return dict(seed=seed, kind=kind, history=history, prediction=decisions(history),
                release=offer.release, deadline=None if offer.release is None else offer.release+offer.arrival)


def run(slot):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    model = panel.residual.fit(panel.residual.pairs()[:4], False)
    files = {Path(__file__), ROOT/'PROTOCOL.md'}
    files.update(Path(m.__file__) for m in (prior, panel, scene, scene.study, identity_gap, separation,
                 panel.optics, panel.residual, prior.audit))
    rows = [trial(i, k, model) for i in range(slot, 12, 4) for k in KINDS]
    data = dict(rows=rows, cpu=process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):prior.audit.digest(f) for f in files})
    (ROOT/f'views-{slot}.json.gz').write_bytes(gzip.compress(json.dumps(data, allow_nan=False).encode(), mtime=0))


def grade():
    files = {Path(__file__)}
    batches = [prior.audit.load(ROOT/f'views-{slot}.json.gz', files) for slot in range(4)]
    rows = [r for batch in batches for r in batch['rows']]
    assert len({(r['seed'], r['kind']) for r in rows}) == len(rows) == 60
    result = {}
    for method in ('original', 'retained', 'relock'):
        scores = {}
        for k in KINDS:
            block = [r for r in rows if r['kind']==k]
            grants = []
            for r in block:
                assert r['prediction'] == decisions(r['history'])
                t = r['prediction'][method]
                if t is not None:
                    assert t == r['prediction']['original']
                    grants.append((r['seed'], t, r['release'], r['deadline']))
            scores[k] = dict(grants=len(grants), early=sum(s is not None and t<s for _,t,s,_ in grants),
                             timely=sum(s is not None and s<=t<d for _,t,s,d in grants),
                             seeds=[i for i,*_ in grants])
        result[method] = scores
        print(method, [(k, s['grants'], s['early'], s['timely']) for k,s in scores.items()])
    result.update(cpu=sum(b['cpu'] for b in batches),
                  pins={str(p.resolve().relative_to(Path.cwd())):prior.audit.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result, allow_nan=False)+'\n')


if __name__ == '__main__':
    run(int(sys.argv[1])) if sys.argv[1:] else grade()
