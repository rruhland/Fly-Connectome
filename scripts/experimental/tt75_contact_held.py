"""Frozen learned-contact filter on the six earlier release-disjoint RGB tapes."""
import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt75_incoming_state as held
from .tt75_contact_filter import ContactFlight,ContactEstimate,MODEL
from .tt91_packed_retina import CulledMonoRetina
from .tt4_transfer_trial import _read,_write,_hash

ROOT=held.ROOT/'contact-learning'
PLAN=ROOT/'held.protocol.json'


def freeze():
    original=_read(held.PLAN)
    model=_read(MODEL)
    with __import__('numpy').load(model['source']) as archive:
        training=set(archive['groups'][:,0].tolist())
    if training&{r['id'] for r in original['rows']}:raise ValueError('Contact practice overlaps held releases')
    p=dict(original,schema='tt75_learned_contact_held_v1',
        model_sha256=_hash(MODEL),contact_filter_sha256=_hash(Path(__file__).with_name('tt75_contact_filter.py')),
        host_sha256=_hash(Path(__file__)),renderer_sha256=_hash(Path(__file__).with_name('tt91_packed_retina.py')),
        scope='Same six fixed actual action tapes as original TT75, all disjoint from public optical contact training. Learned finite-contact ensemble estimates current state from earlier/current RGB only. Original legacy and evaluator-only exact-state recognitions remain. Pixel-exact CulledMono renderer, unchanged sampling/ball/physics. No motor search, data fitting, outcome selection or changed issued commands. Retain all public120Hz points and inferred uncertainty; native state read only by the existing evaluator after estimates. Compare before any real-policy promotion.')
    _write(PLAN,p)


def run(out):
    p=_read(PLAN)
    if (_hash(MODEL)!=p['model_sha256'] or _hash(Path(__file__).with_name('tt75_contact_filter.py'))!=p['contact_filter_sha256']
            or _hash(Path(__file__))!=p['host_sha256']):raise ValueError('Changed frozen contact filter')
    registry={};counter=[0];original_write=held.school._write

    class Camera(CulledMonoRetina):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            case=p['rows'][counter[0]];counter[0]+=1
            self.cell={'points':[],'uncertainty':[]};registry[case['id']]=self.cell

        def capture(self,now):
            result=super().capture(now);point=result[0]
            self.cell['points'].append(dict(time=float(now),point=None if point is None else point.tolist()))
            return result

        def close(self):
            context=self.crop.renderer._gl_context
            if context is not None:context.make_current()
            super().close()

    class Filter(ContactFlight):
        def __init__(self,*a,**kw):
            super().__init__(*a,model=MODEL,**kw)
            self.cell=registry[p['rows'][counter[0]-1]['id']]

        def fit(self,now):
            result=super().fit(now)
            if result is not None and isinstance(result[1],ContactEstimate):
                e=result[1]
                self.cell['uncertainty'].append(dict(time=float(now),sigma_p=e.sigma_p.tolist(),
                    sigma_v=e.sigma_v.tolist(),sigma_w=e.posterior.tolist(),contact_probability=e.contact_probability,
                    force_parameters=e.particles[:,9:12].mean(0).tolist()))
            return result

    def save(path,data):
        if Path(path)==out:
            data['contact_model_sha256']=p['model_sha256']
            for row in data['rows']:
                cell=registry.get(row['case']['id'])
                if cell is not None:
                    row['public_stereo_points']=cell['points'];row['contact_filter_uncertainty']=cell['uncertainty']
        original_write(path,data)

    with patch.object(held,'PLAN',PLAN),patch.object(held,'DenseFlight',Filter), \
         patch.object(held,'Retina',Camera),patch.object(held.school,'_write',save):
        held.run(out,6)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('plan','run'))
    p.add_argument('--out',type=Path,default=ROOT/'held.json.gz')
    p.add_argument('--model',type=Path,default=MODEL);p.add_argument('--plan',type=Path,default=PLAN);a=p.parse_args()
    MODEL=a.model;PLAN=a.plan
    freeze() if a.mode=='plan' else run(a.out)
