"""CL1635. How much does the synthetic sensor's delay limit early evidence?"""
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import fall_origin_score as score
from .fall_origin_score import ROOT, age, observer

KINDS = ('fast','swap30','nudge')
STORE = ROOT/'exposures.json.gz'


def capture(g,kind,model,modules):
    from . import desk_marks
    from .earlier_reference import fresh, panel
    reads = []
    sensor_info = {}
    construct = fresh.motion_case
    wrist = desk_marks.LightTrack()

    def motion(seed,k):
        offer = construct(seed,k)
        if kind == 'fast':
            offer.nudge = .030/.064
            offer.arrival = offer.deadline(k)
        return offer

    class Delivery(panel.separation.Images):
        def __init__(self,rig,sensor,seed,fit):
            limit = replace(sensor,age=sensor.shutter/2)
            assert limit.age < sensor.age and max(limit.exposure(0.)) <= 0.
            sensor_info.update(shutter=sensor.shutter,previous=sensor.age,current=limit.age)
            super().__init__(rig,limit,seed,fit)

        def read(self,now,sample,overlay):
            row = dict(read=now, side=[], wrist=[])
            reads.append(row)

            def record(k,t,image):
                overlay(k,t,image)
                entry = dict(t=t,digest=sha256(image.tobytes()).hexdigest())
                if k:
                    entry['mark'] = wrist.locate(t,image)
                row['wrist' if k else 'side'].append(entry)

            yield from super().read(now,sample,record)

    with (patch.object(fresh,'motion_case',motion), patch.object(panel.separation,'Images',Delivery),
          patch.object(panel.sense,'Support',age.Earlier)):
        r = fresh.trial(g,'nudge' if kind == 'fast' else kind,model,modules)
    cue = age.grade.grade(r)['times']['both']
    delivered = [(row['read'],im) for row in reads for im in row['side']]
    for (now,im),f in zip(delivered,r['features'],strict=True):
        assert (now,im['t']) == (f['read'],f['stamp'])
        im['mark'] = f['mark']
    return dict(kind=kind,reads=reads,sensor=sensor_info,bilateral=cue,
                locks=[z['gate']['read'] for z in r['history'] if z['lock']],
                **{k:r[k] for k in ('seed','prefix','ready','research','release','deadline')})


def check(old,new):
    assert all(old[k] == new[k] for k in ('prefix','seed','kind','release','deadline'))
    for a,b in zip(old['reads'],new['reads'],strict=True):
        assert a['read'] == b['read']
        for view in ('side','wrist'):
            assert [f['t'] for f in a[view]] == [f['t'] for f in b[view]]
            if a['read'] <= 0.:
                assert a[view] == b[view]


def generate(old):
    import cv2
    from .earlier_reference import panel,ready_gate
    cv2.setNumThreads(1)
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4],False)
    rows = []
    with ready_gate.pinned() as modules:
        for g in range(8):
            for kind in KINDS:
                item = capture(g,kind,model,modules)
                check(old[162600+g,kind],json.loads(json.dumps(item)))
                rows.append(item)
                print(g,kind,round(process_time(),2),flush=True)
    files = [Path(__file__),ROOT/'LATENCY.md',ROOT/'results.json',
             Path(panel.scene.sim.motor.prior.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest()
            for p in files}
    pins.update(modules.pins)
    block = dict(pins=pins,rows=rows,cpu=process_time())
    with STORE.open('xb') as f:
        raw = json.dumps(block,allow_nan=False,separators=(',',':')).encode()
        f.write(gzip.compress(raw,mtime=0))


def joint(rows):
    # At the valid joint read the same two checks are already present. No look-ahead.
    updated = [dict(r,bilateral=score.together(r)) for r in rows]
    return score.summary(updated,'now')


def analysis(cases):
    rows = list(cases.values())
    return dict(now=score.summary(rows,'now'), frozen=score.summary(rows,'coincident'),
                current=joint(rows))


def matched(old,new):
    original = {k:old[k] for k in new}
    results = dict(full=analysis(old),original=analysis(original),limit=analysis(new))
    for label,cases in (('original',original),('limit',new)):
        pairs = []
        for g in range(8):
            for k in ('fast','nudge'):
                a,b = cases[162600+g,k],cases[162600+g,'swap30']
                diff = score.divergence(a,b)
                first = diff['either']['image']
                if k == 'fast':
                    assert first > .064
                pairs.append(dict(seed=a['seed'],kind=k,diff=diff,deadline=a['deadline'],
                                  lead_ms=1000*(a['deadline']-first)))
        results[label]['pairs'] = pairs
    return results


def verify(old):
    data = json.loads(gzip.decompress(STORE.read_bytes()))
    for p,digest in data['pins'].items():
        if p.startswith(('scripts/','artifacts/')):
            assert sha256(Path(p).read_bytes()).hexdigest() == digest
    new = {}
    for r in data['rows']:
        k = r['seed'],r['kind']
        check(old[k],r)
        new[k] = dict(r,values=score.trace(r['reads']))
    assert len(new) == 24
    return matched(old,new)


def main():
    old = score.load()[0]
    if not STORE.exists():
        generate(old)
    result = dict(stats=verify(old),digest=sha256(STORE.read_bytes()).hexdigest())
    path = ROOT/'latency.json'
    if path.exists():
        assert result == json.loads(path.read_bytes())
    else:
        with path.open('x') as f:
            json.dump(result,f,allow_nan=False,separators=(',',':'))
            f.write('\n')


if __name__ == '__main__':
    main()
