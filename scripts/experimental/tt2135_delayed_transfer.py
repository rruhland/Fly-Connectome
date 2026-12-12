"""Fit continuous late controls from public camera and new encoder measurements."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2134_learn_preparation as A
from .tt4_transfer_trial import _hash,_read,_write

P,R,H,L,T,K,D,W = A.P,A.R,A.H,A.L,A.T,A.K,A.D,A.W
ROOT = Path('artifacts/tt2135_delayed_transfer')
PLAN = ROOT/'protocol.json'
J = A.J
TIMES = np.arange(-12,17)
KEYS = ('onset','body','camera','both')
TARGETS = ('parameters','goals')
PREFIXES = ('original','learned')


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (A,P,R,H,L,T,K,W)]
    paths += [Path(__file__),A.PLAN,A.BANK,A.ROOT/'summary.json',P.PLAN,P.ROOT/'summary.json',
              H.DATA,R.DATA,K.DATA,R.B.PLAN]
    _write(PLAN,dict(pins=W.T.G.B.A.pins(paths),keys=KEYS,targets=TARGETS,delay=J,
        method='After exactly six initial commands, compare TT2133 and TT2134 '
        'preparations with their own 31 earlier practice trials. Regress the '
        'successful offsets or their mirrored reference displacements aligned '
        'to the predicted contact clock, using kernel ridge. Compare public '
        'onset only, fresh encoder lag, second archived camera observation, or '
        'both. Frozen archived camera prefixes may change in live play. Refresh '
        'joint readings from each preparation, check prefix identity, use one '
        'continuous joint schedule. Compare to leaving the prefix uncorrected. '
        'No privileged state, practice outcomes or late teacher adjustments '
        'at inference. Same 12 and six historical held approaches.',
        gate='Advance for at least three returns on 12 and two on six with '
        'two more than that preparation without adjustment. Credit late '
        'data for two more than matched onset-only and no loss on either group.'))


def features(t,x,body):
    a = W.key([t],None,0)
    sign = A.fold(t)
    old = H.estimate(t['x'],0)
    new = H.estimate(x,J)
    delta = (new-old)*[sign[0],1,1,sign[0],1,1]/[.018,.036,.65,.4,.5,.5]
    q = body[J,6:11]
    lag = (body[J-1,11:16]-q)*sign/.10
    dq = (q-body[J-1,6:11])*sign/.04
    return np.array([np.r_[a,delta if k in ('both','camera') else np.zeros(6),
        np.r_[lag,dq] if k in ('both','body') else np.zeros(10)] for k in KEYS])


def interp(x,t,y):
    return np.column_stack([np.interp(x,t,v) for v in y.T])


def teach(t,limits,base,win,eta):
    delta = (A.prefix_goals(t,limits,win)-A.prefix_goals(t,limits,base))
    assert np.max(abs(delta))<1.e-10
    rate = (win-base)*limits[0,:5]
    displacement = np.cumsum(rate,axis=0)*A.fold(t)
    return interp(TIMES,np.arange(len(base))+1-eta,displacement).ravel()


def decode(t,limits,base,eta,adjust):
    delta = interp(np.arange(len(base))+1-eta,TIMES,adjust.reshape(-1,5))*A.fold(t)
    delta[:J] = 0.
    stride,lo,hi = limits[:,:5]
    ref = np.array(t['ref'][:5])
    nominal = ref.copy()
    out = base.copy()
    for j,u in enumerate(base):
        nominal = np.clip(nominal+stride*u,lo,hi)
        if j>=J:
            out[j] = np.clip((np.clip(nominal+delta[j],lo,hi)-ref)/stride,-.8,.8)
        ref = np.clip(ref+out[j]*stride,lo,hi)
    return out


def models(keys,params,goals,indices):
    return [[L.fit(q[indices],y) for q in keys.transpose(1,0,2)] for y in (params,goals)]


def run(name):
    slot = PREFIXES.index(name)
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    a,m,sim = L.setup(slot)
    train,test = R.B.packets(m)
    optics = R.B.Z.E.bank()[2]
    ref = _read((A if slot else P).ROOT/'summary.json')['rows']
    with np.load(R.DATA) as d:
        trace = d['trace']
    with np.load(A.BANK) as d:
        prep = dict(d)
    keys,params,goals,indices,out = [],[],[],[],[]
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,p,w,c,latch) in enumerate(train+test):
            assert ref[i]['prefix']==r['prefix']
            t = w['ticks'][0]
            q,eta = K.predict(t['x'],optics)
            prefix = R.baseline(t,m.limits,optics)[:J]
            if slot:
                prefix,_ = A.prepare(t,m.limits,prep,optics)
            issued = A.prefix_goals(t,m.limits,prefix)[-1]
            def motor(z):
                return A.finish(prefix,issued,m.limits,q,eta,z)[0]
            base = motor(np.zeros(10))
            _,tr = R.trial(a,sim,c,latch,base[None])
            prev = ref[i]['body'] if slot else trace[i,:J+1,6:16]
            np.testing.assert_allclose(tr[0,:J,6:16],np.array(prev)[:J],atol=1.e-9)
            np.testing.assert_allclose(tr[0,J,6:11],np.array(prev)[J,:5],atol=1.e-9)
            keys.append(features(t,w['ticks'][J]['x'],tr[0]))
            if i<31 and ref[i]['late']['paid']:
                z = np.array(ref[i]['late']['z'])
                params.append(z)
                indices.append(i)
                goals.append(teach(t,m.limits,base,motor(z),eta))
            if i==30:
                fits = models(np.stack(keys),np.stack(params),np.stack(goals),indices)
            if i>=31:
                options = [base]
                for j,group in enumerate(fits):
                    for key,fit in zip(keys[-1],group,strict=True):
                        y = L.infer(key,fit)[0]
                        options.append(decode(t,m.limits,base,eta,y) if j else motor(y))
                z,track = R.trial(a,sim,c,latch,np.stack(options))
                np.testing.assert_allclose(track[:,:J+1,6:11]-tr[:,:J+1,6:11],0.,atol=1.e-9)
                out.append(dict(moves=options,legal=z['legal'],approach=z['approach'],exit=z['exit']))
    f = ROOT/f'{name}.npz'
    np.savez_compressed(f,keys=keys,indices=indices,params=params,goals=goals,
        **{k:np.stack([r[k] for r in out]) for k in out[0]})
    _write(f.with_suffix('.json'),dict(data=_hash(f),plan=_hash(PLAN)))


def report():
    files = [PLAN]
    stats,passed,late = {},[],[]
    for name in PREFIXES:
        f = ROOT/f'{name}.npz'
        files.extend([f,f.with_suffix('.json')])
        assert _read(f.with_suffix('.json'))==dict(data=_hash(f),plan=_hash(PLAN))
        with np.load(f) as d:
            y = d['legal'].astype(bool)
        stats[name] = dict(base=[int(y[:12,0].sum()),int(y[12:,0].sum())])
        for i,target in enumerate(TARGETS):
            block = y[:,1+i*4:5+i*4]
            counts = np.stack([block[:12].sum(0),block[12:].sum(0)],axis=1)
            stats[name][target] = counts.tolist()
            for k,v in zip(KEYS,counts,strict=True):
                if v[0]>=3 and v[1]>=2 and v.sum()>=y[:,0].sum()+2:
                    passed.append([name,target,k])
                if (v>=counts[0]).all() and v.sum()>=counts[0].sum()+2:
                    late.append([name,target,k])
    return dict(pins=W.T.G.B.A.pins(files),stats=stats,passed=passed,late=late)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'],s['passed'],s['late'])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
