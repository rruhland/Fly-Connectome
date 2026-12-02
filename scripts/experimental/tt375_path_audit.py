"""Quantify the actual camera/encoder cross-axis effect, only after exploration."""
from pathlib import Path

import numpy as np

from . import tt375_visual_practice as t
from .tt4_transfer_trial import _hash,_read,_write


def run():
    p=_read(t.PLAN);result=_read(t.RESULT)
    clock=p['start_public_search_clock']+13
    zero=_read(t.ROOT/'physical/zero.json.gz');docs=[('zero',zero,_read(t.stereo.BASE))]
    folder=t.ROOT/'physical';pins={}
    for e in result['executed_exploration']:
        name=e['w']['id'];q=folder/(name+'.json.gz');qcam=folder/(name+'-camera.json.gz')
        info=_read(q);key=_read(qcam)
        if _hash(q)!=e['receipt'] or _hash(qcam)!=e['optical']:raise ValueError('Detached actual optical effect')
        pins[str(q)]=_hash(q);pins[str(qcam)]=_hash(qcam)
        docs.append((name,info,key))
    ans=[]
    for name,r,o in docs:
        native=o['raw'];s=next(q for q in native['stereo_exposures'] if q['tick']==clock)
        center=np.array(native['encoder_blade'][clock][7:10]);ball=np.asarray(s['point']);dist=ball-center
        n=sum(x!=y for x,y in zip(zero['issued_suffix'],r['issued_suffix']))
        ans.append(dict(name=name,real_photo=s['point'],encoder_FK_center=center.tolist(),gap_vector_m=dist.tolist(),
                       gap_m=float(np.linalg.norm(dist)),nonidentical_actual_commands=n,geometry=r['decision_geometry_public_only'],
                       CAD=r['cad'],actual_native_before_arm=r['actual_incoming']))
    a=dict(input_plan_sha256=_hash(t.PLAN),input_learning_sha256=_hash(t.RESULT),auditor_sha256=_hash(Path(__file__)),
           measured_camera_clock=clock,scope='fixed postgraded pre-contact public optical position and own encoders. '
                  'None of these differences authorizes a future action or reveals native ball state to the learner.',
           rows=ans,pins=pins)
    _write(t.ROOT/'cross-axis-audit.json',a)
    return a


if __name__=='__main__':run()
