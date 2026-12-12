"""Replicate the unchanged TT736 continuous arrival readout on the TT710 histories."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from . import tt736_phase_field as P
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt737_phase_transfer')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    P.check()
    src = P.ROOT/'summary.json'
    assert _read(src)['stats']['advance']==[2]
    files = [Path(__file__),Path(P.__file__),P.PLAN,src,P.M.F.MODEL,P.H.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='All 344 TT710 historical arrivals in TT712. TT736 methods unchanged including '
        'crossing-only and anchor, with phase the single primary result. No fitted changes. '
        'Distinguish improvements on real prior faults from changes to prior modeled faults. '
        'Report optical placement, openings, and error localization. No fresh play.',
        gate='Proceed to native games with phase for >=5 net legal gains vs original with '
        '<=5 losses and no net loss on openings. Require modeled ordinary agreement >=90%. '
        'Do not substitute controls for a failed primary result.'))


def check():
    P.check()
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())


def run():
    check()
    rows,meta = P.H.collect('transfer')
    assert meta['files']==_read(P.H.ROOT/'summary.json')['results']['transfer']['files']
    with np.load(P.M.BANK) as z:
        model = P.M.Model(z)
    start = process_time()
    data = P.prepare(rows,model)
    fit = process_time()-start
    P.E.F.compiled()
    with get_context('fork').Pool(4,initializer=P.R.init) as pool:
        y,cpu = zip(*pool.map(P.grade,data,chunksize=3))
    v = np.stack(y)
    first = np.array([r['first'] for r in rows])
    paid = np.array([r['case']['paid'] for r in rows])
    rim = np.array([r['rim'] for r in rows])
    out = P.R.summary(v,first)
    a,b = v[:,[0,2],1].T.astype(bool)
    out.update(correct=int(sum(a==paid)),matched_rescues=int(sum(~paid&~a&b)),
               matched_loss=int(sum(paid&a&~b)),rim=P.R.summary(v[rim],first[rim]))
    out['advance'] = bool(sum(b)-sum(a)>=5 and sum(a&~b)<=5 and sum(b&first)>=sum(a&first)
                          and out['correct']>=.9*len(rows))
    print(out,fit,sum(cpu))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=out,roles=P.ROLES,
        prepare_cpu=fit,grade_cpu=sum(cpu),arrivals=[r['case']['arrival'] for r in rows],grades=v.tolist()))


if __name__=='__main__':
    design() if sys.argv[1]=='design' else run()
