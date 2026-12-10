"""Single previously fixed public-demand split; no threshold fit or search."""
from pathlib import Path
from collections import Counter
import numpy as np
from . import tt533_coupled_course as S
from . import tt528_next_receipt as prior
from .tt4_transfer_trial import _read,_write,_hash


def main():
    p=S.check();result=S.report(p)
    if not result['complete']:raise ValueError('Complete fixed panel first')
    W={w['key']:w for w in _read(S.SOURCES)['rows']};rows=[];groups={}
    for r in result['rows']:
        cut=W[r['key']]['receipt'][r['leg']]['cut']
        bucket,raw=prior.context(np.asarray(cut['x']),np.asarray(cut['q']))
        c=r['comparison']
        rows.append(dict(id=r['id'],leg=r['leg'],width_audit_only=r['scope'],role=r['role'],kind=r['kind'],
            bucket=prior.CONTEXT[bucket],demand_m=raw,stock=c['stock'],pulse=c['alt'],
            next_stock=c['stock_next'],next_pulse=c['alt_next'],answered_pulse=c['alt_power']))
    for bucket in prior.CONTEXT:
        x=[r for r in rows if r['bucket']==bucket]
        groups[bucket]=dict(n=len(x),stock_legal=sum(r['stock']==1 for r in x),
            pulse_legal=sum(r['pulse']==1 for r in x),next_stock=sum(r['next_stock'] for r in x),
            next_pulse=sum(r['next_pulse'] for r in x),
            answered_repair_ids=[r['id'] for r in x if r['stock']==0 and r['pulse']==1 and r['answered_pulse']],
            paid_loss_ids=[r['id'] for r in x if r['stock']==1 and r['pulse']==0])
    out=dict(protocol_sha256=_hash(S.PLAN),previous_context_source_sha256=_hash(Path(prior.__file__)),
        threshold_m=prior.MARGIN,threshold_fitted=False,only_preexisting_split_evaluated=True,
        policy_inputs='Only current public x/q and generic public calibrated blade map, not original width or referee.',
        groups=groups,rows=rows,new_native_controls=0,
        scope='Historical-panel diagnostic only. Any new eligibility rule requires separately frozen independent full games; '
              'no new threshold is selected here.')
    _write(S.ROOT/'public-demand.json',out)
    print(groups,rows,flush=True)


if __name__=='__main__':main()
