"""CL1826. Challenges in measurement space, after detection, with no action attached."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import size_memory as model, release_shadow as images

ROOT = Path('artifacts/cl1826_size_memory')


def measured(raw,source):
    if source=='desk':
        def point(q):
            if not all(q[k] for k in ('dx_r','gap_r','ball_radius_ratio')):
                return None
            good = all(q[k]=='1' for k in ('face','wrist','point'))
            return model.Mark(float(q['frame_ms'])/1000.,float(q['dx_r']),-float(q['gap_r']),
                              float(q['ball_radius_ratio']),good,float(q['read_ms'])>=0)
        return [[point(q) for q in raw if int(q['id'])==i and float(q['read_ms'])<150] for i in range(51,59)]
    out = []
    for item in raw['observations'][source]:
        marks = item['shade']
        assert all(q['ball'] for q in marks[:5])
        r = float(np.median([q['ball'][2] for q in marks[:5]]))
        out.append([model.Mark(q['stamp'],*(v/r for v in q['ball']),True,q['early'])
                    if q['ball'] else None for q in marks[5:]])
    return out


def count(rows,role):
    group = [r for r in rows if r['large']]
    def supports(label):
        return sum(int(r['checks'].get(label,{}).get(role,False)) for r in group)
    rejected = set(r['drop'] for r in group if not r['checks']['true'][role])
    total = set(r['drop'] for r in group)
    a = [r for r in rows if not r['large'] and r['checks']['true']['ordinary'] and r['checks']['true']['path']]
    return dict(n=len(group),authentic=supports('true'),eligible=len(total),complete=len(total-rejected),
                first=sum(int(r['first'] and r['checks']['true'][role]) for r in group),
                lateral=supports('x1')+supports('x-1'),vertical=supports('y1')+supports('y-1'),
                hold=supports('hold'),small=supports('small'),large=supports('large'),
                inside=sum(int(r['checks']['small']['ordinary']) for r in group),
                fast=len(a),supported=sum(int(r['checks']['true'][role]) for r in a))


def main():
    raw,hashes = images.prior.study.sources()
    p = images.ROOT/'results.json.gz'
    data = json.loads(gzip.decompress(p.read_bytes()))
    inputs = [ROOT/'PROTOCOL.md',Path(__file__),Path(model.__file__),p,Path(images.prior.study.__file__)]
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in inputs}
    out = dict(sources=hashes,pins=pins,rows={},stats={})
    for name in ('desk','fast','moved'):
        drops = measured(raw['optical'] if name=='desk' else data,name)
        carry,reset = [model.replay(drops,use) for use in (True,False)]
        out['rows'][name] = dict(carry=carry,reset=reset)
        out['stats'][name] = dict(carry=count(carry,'predict'),reset=count(reset,'predict'),
                                  path=count(carry,'path'),held=count(carry,'held'))
    out.update(cpu=process_time())
    with (ROOT/'results.json').open('x') as f:
        json.dump(out,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
