"""Post-result causal crossover: issue the fitted TT590 field on just the trained receive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch
import multiprocessing as mp

import numpy as np

from . import tt590_continuation_course as T
from .tt4_transfer_trial import _hash,_read,_write

PLAN=T.ROOT/'crossover-protocol.json'
REPORT=T.ROOT/'crossover-results.json'
ORIGINAL=T.J.Motor
CONTINUATION=T.continue_point


class OneReceive(ORIGINAL):
    def __init__(self,w):
        super().__init__(w)
        self.calls=0;self.returned_at=None;self.first_material=None
        self.last_material=None

    def direct(self,x,q,ref,stride,lo,hi,u,prev,probe=None):
        count=self.calls;self.calls+=1
        if self.returned_at is None and x is not None and x[4]>.85:
            self.returned_at=count
        if self.returned_at is not None:return u
        a=super().direct(x,q,ref,stride,lo,hi,u,prev,None)
        if max(abs(a-u))>=.025:
            if self.first_material is None:self.first_material=count
            self.last_material=count
        return a

    def audit(self):
        a=super().audit()
        return dict(a,first_observed_outward=self.returned_at,
                 first_material=self.first_material,last_material=self.last_material,clocks=self.calls)


def after(*args):
    args=(*args[:-1],T.NULL)
    return CONTINUATION(*args)


def filename(c,role):
    return T.ROOT/f'checkpoint1-{c["slot"]:02d}-{role}.json.gz'


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):
            raise ValueError('Frozen post-result crossover input changed')
        return p
    p=T.check();r=_read(T.RESULT)
    if r['initial_checkpoint']['qualified']:raise ValueError('This tests the closed original dose, not a new actor')
    files=[Path(__file__),T.PLAN,T.RESULT,T.ROOT/'first-weights.json',
           *(filename(c,k)for c in p['checkpoint'] for k in ('zero','trial'))]
    z=dict(frozen='Exact same fitted weights and already measured eight rooted native start states. '
                   'This post-result causal mechanism check reruns only one physical receive with the acquired field, '
                   'then restores truly continuous ordinary commands immediately on publicly observed outward visual motion. '
                   'No refit, no deploy claim or fresh test. Keep original full-carry draw and score.',
           roots=[q['slot']for q in p['checkpoint']],pins={str(f):_hash(f)for f in files})
    _write(PLAN,z)
    return z


def run(c):
    p,_,_ = T._W
    seal()
    prior={k:_read(filename(c,k))for k in ('zero','trial')}
    f=T.ROOT/f'crossover-{c["slot"]:02d}-once.json.gz'
    if not f.exists():
        d,i=T.origin(p,c)
        w=np.asarray(_read(T.ROOT/'first-weights.json')['model'])
        with (patch.object(T.S.M.C.core,'draw',T.A.DRAW),T.S.C.NEAR.local.partner.enabled([]),
             patch.object(T.J,'Motor',OneReceive),patch.object(T,'continue_point',after)):
            root=T.A.snapshot(c)
            if root is None or prior['zero']['cut']!=root['cut']:raise ValueError('Exact given state did not reappear')
            z=T.branch(c,root,w,None,d,i)
        if z['target']['incoming']!=prior['zero']['target']['incoming']:
            raise ValueError('Different incoming ball')
        if z['motor']['first_observed_outward'] is not None and z['motor']['last_material'] is not None:
            assert z['motor']['last_material']<z['motor']['first_observed_outward']
        _write(f,dict(z,id=c['id'],slot=c['slot'],crossover=_hash(PLAN)))
    z=_read(f)
    if z['crossover']!=_hash(PLAN):raise ValueError('Existing native result not enrolled here')
    rows=dict(stock=prior['zero'],every=prior['trial'],once=z)
    ans=dict(id=c['id'],applied_once_probe_window=z['motor'],record=str(f),
             score={k:v['total']for k,v in rows.items()},legal={k:v['target']['legal']for k,v in rows.items()},
             next={k:v['target']['next_legal']for k,v in rows.items()},
             material={k:v['motor']['material']for k,v in rows.items()},
             cpu_s=z['point_cpu_s'],same_incoming=True)
    print('TT590 causal crossover',c['id'],ans['score'],ans['material'],flush=True)
    return ans


def main(cores):
    seal();p=T.check(); t=perf_counter()
    cx=mp.get_context('spawn')
    with ProcessPoolExecutor(max_workers=len(cores),mp_context=cx,initializer=T.init,
            initargs=(cores,cx.Value('i',0)))as ex:
        rows=list(ex.map(run,p['checkpoint']))
    total={k:sum(q['score'][k]for q in rows)for k in ('stock','every','once')}
    mats={k:sum(q['material'][k]for q in rows)for k in ('stock','every','once')}
    gains={k:[sum(q['score'][k]>q['score']['stock']for q in rows),
               sum(q['score'][k]<q['score']['stock']for q in rows)]for k in ('every','once')}
    original=_read(T.ROOT/'physical-summary.json')
    acquisition=[q['material'][k]for q in original['fit_rows']for k in ('plus','minus')]
    out=dict(protocol=_hash(PLAN),rows=rows,totals=total,material_clocks=mats,better_worse_against_stock=gains,
             median_material_clocks=dict(training_probe=median(acquisition),
                every=median(q['material']['every']for q in rows),once=median(q['material']['once']for q in rows)),
             utility_vs_stock={k:sum(T.continuous_pay(q['score'][k])-T.continuous_pay(q['score']['stock'])for q in rows)/len(rows)
                               for k in ('every','once')},elapsed_s=perf_counter()-t)
    _write(REPORT,out)
    print('TT590 physical use duration and return totals',total,mats,gains,out['utility_vs_stock'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--cores',nargs='+',type=int,default=[2,3]);a=p.parse_args()
    main(a.cores)
