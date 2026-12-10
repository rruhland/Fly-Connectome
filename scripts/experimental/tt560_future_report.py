"""Read-only display and cost ledger for the sealed TT560 physical course."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import tt560_conditional_future as study
from .tt4_transfer_trial import _read,_write,_hash


def main():
    plan=study.check();result=study.report()
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharey=False)
    fig.suptitle('Two retained paid balls, then eight preassigned physical futures',fontsize=14)
    for ax,g in zip(axes,result['groups'],strict=True):
        stock=np.asarray(g['roles']['stock']['paid']);taught=np.asarray(g['roles']['learned']['paid'])
        x=np.arange(1,len(stock)+1)
        for j,a,b in zip(x,stock,taught,strict=True):ax.plot([j,j],[a,b],color='#bcc6ca',lw=2,zorder=1)
        ax.scatter(x-.06,stock,color='#657786',marker='o',label='Original TT503',zorder=3)
        ax.scatter(x+.06,taught,color='#008b83',marker='s',label='Frozen TT553',zorder=3)
        ax.set_title(f"{g['id']} · {g['width']} · {g['pairs']}/8 pairs")
        ax.set_xlabel('Fixed future stream');ax.set_xticks(range(1,9));ax.set_ylim(bottom=-.6)
        ax.grid(axis='y',alpha=.18);ax.legend(frameon=False)
    axes[0].set_ylabel('Actual legal returns after retained prefix')
    fig.text(.06,.02,'Known anchors; whole policies and reactive TT478. Each primary point ends at its natural terminal. Not fresh-start qualification.',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.92]);fig.savefig(study.ROOT/'future-payments.png',dpi=155,facecolor='white');plt.close(fig)
    files=sorted(study.ROOT.glob('*.json.gz'));controls=paid=0;cpu=wall=0.;prefixes=0;photos=0;points=0
    checks=[];public_clocks=0;counter_checks=0
    for file in files:
        q=_read(file)
        if q.get('protocol_sha256')!=_hash(study.PLAN):raise ValueError('Unrelated physical receipt')
        records=q.get('points',[q['record']])
        for row in records:
            native=study.D.live.native_stats(row['events'],truncated=row['reason']=='timeout')
            if (native['near']!=len(row['counted_times']) or native['far']!=row['offers'] or
                    native['near']!=sum(r['near_landed'] for r in row['placements']['delivered'])):
                raise ValueError('Referee, received-flight and payoff ledgers disagree')
            counter_checks+=1
            if 'public_demonstration' in row:
                if [r['u'] for r in row['public_demonstration']]!=row['actions']:raise ValueError('Public signed action log differs')
                public_clocks+=len(row['public_demonstration'])
            controls+=len(row['actions']);paid+=len(row['counted_times']);points+=1
            cpu+=row['point_cpu_s'];wall+=row['point_wall_s']
            photos+=sum(row.get('captures',{}).values())
        if 'retained_prefix' in q['record']:
            anchor=next(a for a in plan['anchors'] if a['id']==q['record']['card']['id'])
            proof=study.prefix_check(q['record'],study.source(anchor,q['role']))
            if any(v!=q['record']['retained_prefix'][k] for k,v in proof.items()):
                raise ValueError('Stored source prefix certificate differs')
            prefixes+=1;checks.append(proof)
    out=dict(protocol_sha256=_hash(study.PLAN),result_sha256=_hash(study.ROOT/'results.json'),
        report_source_sha256=_hash(Path(__file__)),receipt_hashes={str(f):_hash(f) for f in files},
        actual_controls=controls,actual_paid_including_repeated_prefixes=paid,
        actual_native_points=points,point_loop_cpu_s=cpu,point_loop_wall_s=wall,
        scheduled_stereo_photos=photos,retained_prefix_checks=prefixes,
        native_referee_placement_count_checks=counter_checks,logged_public_signed_controls_checked=public_clocks,
        all_signed_event_arrival_contact_checks_pass=all(all(q['checks'].values()) for q in checks),
        all_second_awards_paid=all(q['second_award_paid'] for q in checks),
        cost_scope='Includes four original source parity points and all32assigned futures plus any legitimate carried points. '
            'Repeated first2payments are physical cost, not new acquired skills. Attempt clock separately includes worker init/report/file overhead.')
    _write(study.ROOT/'cost-and-audit.json',out)
    print(out)


if __name__=='__main__':main()
