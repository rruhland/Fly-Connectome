"""Post-hoc sample-size diagnostic for TT1082. No model selection or new test fit."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import tt1082_capture_policy as P
from .tt4_transfer_trial import _read, _write, _hash

A,X,L = P.A,P.X,P.L
ROOT = Path('artifacts/tt1083_launch_coverage')
PLAN = ROOT/'protocol.json'
OUT = ROOT/'diagnostic.npz'
SIZES = (2,4,8,12,18)
REPS = 12


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(P.__file__),P.PLAN,P.OUT,P.ROOT/'summary.json',
             A.PLAN,A.DATA,L.PLAN,L.CASE]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Exploratory follow-up after TT1082. Freeze its features, readout, gate, '
        'action scaling and label smoothing. Use TT969 only. Repeated launch-held folds '
        'with nested subsets of the other launches. At each size compare center only '
        'and full shift labels on identical launches. Reissue the resulting corrections '
        'in TT951. Also compare mean squared error of clipped estimated base reward '
        'against all TT951 unshifted perturbation labels. No choice among fits. '
        'Different subset draws reuse the same test shots, not independent repeats '
        'or a confidence interval. No model saved. No additional TT957 or TT994 test.',
        sizes=SIZES,repeats=REPS,seed=1083,
        gate='Require exact agreement with both TT1082 complete launch-held results. '
        'A continuing variety limitation would need at least one extra mean legal '
        'return at 18 versus 12 launches and a lower squared prediction error at 18. '
        'Interpret this descriptive criterion separately for both training variants.'))


def subsets(ids):
    rng = np.random.default_rng(1083)
    launches = np.unique(ids)
    assert len(launches)==SIZES[-1]+1
    groups = {k:np.stack([rng.permutation(launches[launches!=k]) for _ in range(REPS)])
              for k in launches}
    return np.stack([groups[k] for k in ids])


def conclude(y,base,sq):
    out = []
    for b,name in enumerate(('center','pooled')):
        wins = y[:,b].sum(0)
        loss = (~y[:,b]&base[:,None,None]).sum(0)
        means = wins.mean(0)
        errors = sq[:,b].mean((0,1))
        out.append(dict(method=name,mean_wins=means.tolist(),mean_loss=loss.mean(0).tolist(),
                        min_wins=wins.min(0).tolist(),max_wins=wins.max(0).tolist(),
                        mean_squared=errors.tolist(),continuing=bool(means[-1]-means[-2]>=1.
                                                                  and errors[-1]<errors[-2])))
    return out


def run():
    cfg = _read(PLAN)
    for path in (PLAN,A.PLAN,L.PLAN):
        assert all(_hash(Path(k))==v for k,v in _read(path)['pins'].items())
    begin = process_time()
    d = L.data()
    ids = d['launch']
    selected = subsets(ids)
    center = np.all(d['xy']==0.,axis=1)
    tables = [P.bank(d,center),P.bank(d,np.ones_like(center))]
    packets = A.games(A.T)
    sources = A.featuresources()
    actions,errors = [],[]
    for k,i in enumerate(d['index']):
        packet = packets[sources[i][0]]
        f,_ = P.features(d['x'][k,center],d['z'][k,:,center.argmax()])
        commands,err = [],[]
        for table in tables:
            for order in selected[k]:
                assert ids[k] not in order
                for n in SIZES:
                    model = P.fit(table,np.isin(ids,order[:n]))
                    pred = np.clip(f@model[:,5],0.,1.)
                    commands.append(P.response(packet,model)[0])
                    err.append(np.mean((pred-d['center'][k])**2))
        actions.append(np.stack(commands))
        errors.append(err)
    a = X.F._world(0)
    cuts = X.F._tt991_cuts()
    cuts[L.INDEX] = L.replacement()
    with np.load(A.F.FIXTURE) as inp:
        prior = inp['prior']
    labels = []
    with X.F.H.U.Y.course(a),X.F.H.S.C.NEAR.local.partner.enabled([]):
        env = X.F._env(a)
        for i,moves in zip(d['index'],actions,strict=True):
            packet = packets[sources[i][0]]
            coeff,where = np.unique(moves,axis=0,return_inverse=True)
            motion = A.drives(prior[i],packet,coeff)
            if i==L.INDEX:
                motion = L.late(motion)
            cuts[i].restore(a)
            actual = X.reference(env,cuts[i].args,motion,np.zeros(2))['legal']
            labels.append(actual[where])
    shape = len(ids),2,REPS,len(SIZES)
    y = np.array(labels).reshape(shape)
    sq = np.array(errors).reshape(shape)
    with np.load(P.OUT) as source:
        np.testing.assert_array_equal(y[:,:,:,-1],np.repeat(source['train_legal'][:,[2,1],None],REPS,2))
    distinct = sum(len(np.unique(b,axis=0)) for b in actions)
    np.savez_compressed(OUT,launch=ids,training=selected,sq=sq,coeff=np.array(actions).reshape(*shape,5),
                        legal=y,sizes=SIZES,paid=d['paid'])
    result = dict(protocol=_hash(PLAN),data=_hash(OUT),sizes=SIZES,repeats=REPS,
                  labels=y.size,distinct=distinct,original=int(d['paid'].sum()),
                  curves=conclude(y,d['paid'],sq),cpu=process_time()-begin)
    _write(ROOT/'summary.json',result)
    print(result)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
