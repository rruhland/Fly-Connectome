import numpy as np

from scripts.experimental.tt126_far_reversal import Cached,Detector,DT,prepare,accel


def test_fast_reset_uses_only_observed_position_prefix_and_preserves_cached_parity():
    cfg=dict(method="piece",sigma=1.0,residual=2.2,split_gain=13.)
    t0=.245; u=np.array([.16,2.40,-1.25]);v=np.array([-.15,-4.90,1.10])
    p=np.array([.041,1.43,1.12]); rows=[]
    for i in range(23):
        t=i*DT; x=t-t0; vel=u if x<0 else v
        z=p+x*vel+.5*x*x*accel(vel)
        rows.append(dict(t=i,exposure=i%2==0,raw=z.tolist() if i%2==0 else None))
    seq=prepare({"frames":rows}); a=Detector(cfg);b=Cached(cfg,seq);out=[]
    for r in rows:
        t=r["t"]*DT
        z,on=a.update(t,r["raw"]);q,yes=b.update(t,r["raw"])
        assert on==yes and (z is None if q is None else np.array_equal(z,q))
        if on:out.append((t,z))
    assert len(out)==1 and t0<=out[0][0]<=t0+.10
    assert np.linalg.norm(out[0][1][3:]-(v+(out[0][0]-t0)*accel(v)))<.5
