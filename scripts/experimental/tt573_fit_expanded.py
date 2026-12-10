"""Fit the unchanged outcome readout on the new actuated data, no held feedback."""
from pathlib import Path
from time import process_time,perf_counter

import numpy as np
import sklearn

from . import tt573_expanded_course as C,tt573_policy as actor
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

MODEL=C.ROOT/'expanded-choice.json'


def fit():
    p=C.check();public=actor.PublicFeatures();X=[];Y=[];groups=[];facts=[];cpu,wall=process_time(),perf_counter()
    cases=[('initial',c)for c in p['initial_practice']]+[('expanded',c)for c in p['practice']]
    pins={str(C.PLAN):_hash(C.PLAN),str(Path(__file__)):_hash(Path(__file__)),str(Path(actor.__file__)):_hash(Path(actor.__file__))}
    parity=0.;unreached=[];unscorable=[]
    for phase,c in cases:
        fn=C.T.path if phase=='initial'else C.dest
        f=fn(c,0)
        if not f.exists():
            missing=C.OUT/f"unreached-{c['index']:03}.json"
            if phase=='expanded'and missing.exists():unreached.append(c['id']);continue
            raise ValueError(f'Practice not complete:{f}')
        base=_read(f);features=public.rows(base['cut'])
        if phase=='initial':
            for k in range(13):parity=max(parity,float(np.max(abs(features[k]-C.F.feature(base['cut'],k)[0]))))
        if parity>1e-12:raise ValueError('Shared public preprocessing changes original feature meanings')
        for k in range(13):
            f=fn(c,k);z=_read(f);pins[str(f)]=_hash(f);y=C.F.credit.grade(base,z)
            if z['cut']!=base['cut']:raise ValueError('Actual matched branches start differently')
            if y is None:unscorable.append(dict(id=c['id'],option=k));continue
            X.append(features[k]);Y.append(y);groups.append((phase,c['index']))
            facts.append(dict(id=c['id'],parent=c.get('parent_id',c['id']),phase=phase,index=c['index'],
                width=c['width'],lesson=c['lesson'],option=k,value=y,source=str(f)))
    X=np.asarray(X);Y=np.asarray(Y);m=C.F.forest(X,Y);trees=C.F.pack(m)
    error=float(np.max(abs(m.predict(X)-C.F.predict(trees,X))))
    if error>1e-12:raise ValueError('Frozen JSON forest differs')
    excluded={c['id']for c in p['permanently_held']}
    if excluded&{c['id']for c in facts}:raise ValueError('Prior held outcomes entered fit')
    _write(MODEL,dict(schema='tt573-same-fixed-forest-more-actual-paired-experience-v1',
        trees=trees,facts=facts,pins=pins,unreached=unreached,unscorable=unscorable,
        training_releases=sorted({c['id']for c in facts}),training_roots=len(set(groups)),
        first_stage_feature_max_difference=parity,json_parity_max_error=error,
        sklearn_version=sklearn.__version__,numpy_version=np.__version__,
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        method='Literal unchanged fixed forest and paired reward labels from the first10 TT573practice roots, '
            'extended with all completednew64. Actual harms retained; following ties reward only observed '
            'paired actual next offers. No previous9held outcomes or complete-game exam/old-retention '
            'outcome tunes features, hyperparameters or action choice. Same13generic calibrated requests; '
            'no native action search, stored motor sequence, reward or ID at inference.'))
    print('TT573 expanded fit',len(X),'rows',len(set(groups)),'roots','unscorable',unscorable,'unreached',unreached,
          'featureparity',parity,'jsonparity',error,flush=True)


if __name__=='__main__':fit()
