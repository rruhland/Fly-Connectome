"""CL1632. Move the appearance model back two images within a visually stable pause."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import pause_match_score as grade
from .pause_match_score import archive as fresh
from .pause_match_images import observer,panel,ready_gate,timing

ROOT = Path('artifacts/cl1632_earlier_reference')
KINDS = ('drop','retreat','gravity','hidden')


class Earlier(observer.Bilateral):
    def observe(self,stamp,image,mark,read):
        result = super().observe(stamp,image,mark,read)
        if self.reference is not None and self.reference[0]==stamp:
            assert len(self.buffer)==5 and result is None
            ref_time,o,_,_ = self.reference
            first = list(self.buffer)[:3]
            images = [im for t,_,im in first]
            self.image_stamp = first[-1][0]
            self.reference = (ref_time,o,images[-1],
                         [observer.core.Flank(images,o,s) for s in observer.core.SIDES])
        if result is not None:
            result['appearance_age'] = stamp-self.image_stamp
            assert result['appearance_age']>result['age']
        return result


class Compare:
    def __init__(self):
        self.old,self.early = observer.Bilateral(),Earlier()

    def observe(self,*args):
        previous = self.old.observe(*args)
        earlier = self.early.observe(*args)
        assert (previous is None)==(earlier is None)
        if previous is not None:
            assert previous['d']==earlier['d'] and previous['age']==earlier['age']
            return dict(previous=previous,earlier=earlier)
        return None


def assess(record,prior,changed):
    for k in ('prefix','history','timeline','release','deadline','research','ready'):
        assert json.loads(json.dumps(record[k]))==prior[k]
    out = {}
    for policy in ('previous','earlier'):
        items = []
        for a,b in zip(record['features'],prior['features'],strict=True):
            p = a['support'] and a['support'][policy]
            assert a['stamp']==b['stamp'] and a['read']==b['read']
            assert json.loads(json.dumps(a['mark']))==b['mark']
            if policy=='previous':
                shown = {k:v for k,v in p.items() if changed or k!='higher'} if p else None
                assert shown==b['support']
            items.append(dict(a,support=p))
        r = dict(record,features=items)
        data = grade.grade(r)
        if policy=='previous':
            assert timing.trial(r)==timing.trial(prior)
        trace = [{k:f[k] for k in ('stamp','read','support')} for f in items if f['support']]
        out[policy] = dict(data,observations=trace)
    return out


def run(slot):
    import cv2
    cv2.setNumThreads(1)
    model = panel.panel.residual.fit(panel.panel.residual.pairs()[:4],False)
    files = [ROOT/'PROTOCOL.md',Path(__file__),*(Path(m.__file__) for m in
              (panel,fresh,observer,observer.core,grade,timing,ready_gate))]
    rows = []
    with ready_gate.pinned() as modules,patch.object(panel.sense,'Support',Compare):
        pins = modules.pins.copy()
        for g in (slot,slot+4):
            for changed in (False,True):
                path = (fresh.ROOT if changed else panel.ROOT)/f'room-{g}.json.gz'
                files.append(path)
                block = json.loads(gzip.decompress(path.read_bytes()))
                pins.update(block['pins'])
                for k in KINDS:
                    old, = [z for z in block['rows'] if z['kind']==k and z['seed']%100==g]
                    r = fresh.trial(g,k,model,modules) if changed else panel.render(g,k,model,modules)
                    item = assess(r,old,changed)
                    rows.append(item)
                    print(r['seed'],k,[v['times']['both'] for v in item.values()],process_time(),flush=True)
    pins.update({str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files})
    with (ROOT/f'block-{slot}.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(rows=rows,pins=pins,cpu=process_time()),
                              allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    run(int(sys.argv[1]))
