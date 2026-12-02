"""Check what directions the observed paired interventions can identify."""
import numpy as np

from . import tt402_exit_fit as f
from .tt4_transfer_trial import _read,_write,_hash


def run():
    d=_read(f.FITTED);p=[a for a in d['contrasting_action_effects'] if a['dv'] is not None]
    u=np.array([a['a'] for a in p]);y=np.array([a['dv'] for a in p]);e=[]
    m=f.weighted(u,y,np.ones(len(u)),.20)
    for j,a in enumerate(p):
        take=np.arange(len(u))!=j; z=f.weighted(u[take],y[take],np.ones(take.sum()),.20)
        e.append(dict(id=a['id'],prediction=(u[j]@z).tolist(),observed=y[j].tolist()))
    band={}
    for paid in (False,True):
        a=[r for r in d['pure_optical_and_actual_public_reward'] if r['departure'] and r['reward']==paid]
        v=np.array([r['departure']['velocity'] for r in a])
        band[str(paid)]=dict(n=len(a),releases=sorted({r['id'] for r in a}),
                             observed_10_50_90_mps=np.quantile(v,[.10,.5,.9],axis=0).tolist())
    result=dict(fit_sha256=_hash(f.FITTED),inputs=['push','face-lift'],
                optical_output=['lateral','forward','up'],design_singular_value=np.linalg.svd(u,compute_uv=False).tolist(),
                pooled_ridge_secant_mps_per_gain=m.tolist(),position_feedback_held_by_release=e,
                rank_quality='Nominal action design rank does not imply the outgoing Jacobian is reliable or covers the target.',
                separate_observed_bands=band,
                native_witness_purpose='Not used for training. Identifies a pre/post-straddling sparse optical fit separately.')
    _write(f.t.ROOT/'sensitivity.json',result)


if __name__=='__main__':run()
