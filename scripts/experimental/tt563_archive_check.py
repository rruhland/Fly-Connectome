"""Cheap input/action and achieved-label inventory before dense motor acquisition."""
from collections import Counter
from pathlib import Path
from time import process_time
import numpy as np

from . import tt536_interleaved_vision as V
from . import tt547_signed_innovation as rail
from .tt4_transfer_trial import _read,_write,_hash
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt563_matched_sensor_motor')


def sensitivity():
    stride,lo,hi=map(np.asarray,_read(rail.CALIBRATION)['rows'][0]['record']['calibration'])
    rows=[];pins={}
    for i,c in enumerate(_read(V.PLAN)['optical_audit']):
        p=V.original(c);public=p.get('record',{}).get('public_demonstration')
        if not public:continue
        source=V.filename('audit','dense',i);dense=_read(source)
        if len(public)!=len(dense['optical_rows']):raise ValueError('Unaligned public body and optical tape')
        ordinary=rail.stock.Player('phased');full=rail.stock.Player('phased')
        sample=[]
        for old,z in zip(public,dense['optical_rows'],strict=True):
            t=z['t'];q=np.asarray(old['q']);ref=np.asarray(old['ref'])
            x=None if z['base'] is None else np.asarray(z['base'])
            y=None if z['used'] is None else np.asarray(z['used'])
            actual=np.asarray(p['actions'][t])
            a=ordinary.command(x,q,ref,stride,lo,hi)
            b=full.command(y,q,ref,stride,lo,hi)
            if not np.array_equal(a,actual):raise ValueError(f'Original command mismatch at{c["id"]}/{t}')
            inward=y is not None and y[4]<-.9
            diff=float(np.max(abs(b-a)))
            # Native truth is diagnostic only, read after both actors return.
            truth=np.asarray(z['native_evaluation_only'])
            improved=(x is not None and y is not None and
                np.linalg.norm(y[:3]-truth[:3])+1.e-3<np.linalg.norm(x[:3]-truth[:3]))
            sample.append(dict(t=t,inward=inward,changed=diff>.025,delta=diff,
                odd_used=z['odd_used'],postbounce=z['native_post_bounce_20ms'],
                phase_changed=ordinary.prior.age!=full.prior.age,
                dense_position_better_by_1mm=bool(improved)))
        def stats(mask):
            a=[r for r in sample if mask(r)]
            return dict(clocks=len(a),changed=sum(z['changed'] for z in a),
                phase_changed=sum(z['phase_changed'] for z in a),
                median_delta=float(np.median([z['delta'] for z in a])) if a else None,
                improved_position_and_changed=sum(z['dense_position_better_by_1mm'] and z['changed'] for z in a))
        rows.append(dict(id=c['id'],width=c['width'],controls=len(sample),actual_paid=len(p['counted_times']),
            entire_stock_action_parity=True,all=stats(lambda r:True),inward=stats(lambda r:r['inward']),
            odd_accepted=stats(lambda r:r['inward'] and r['odd_used']),
            near_bounce=stats(lambda r:r['inward'] and r['postbounce']),
            scope='Both actors have their own chronological public-input history but factual original body/reference: no alternative motor was physically issued.'))
        pins[str(source)]=_hash(source);pins[c['path']]=_hash(Path(c['path']))
    return rows,pins


def inventory():
    branches=[];pins={}
    for family,folder,plan_key in [('TT553',Path('artifacts/tt553_relative_practice'),'assignments'),
                                 ('TT559',Path('artifacts/tt559_learner_body'),'cases')]:
        plan=_read(folder/'protocol.json');pins[str(folder/'protocol.json')]=_hash(folder/'protocol.json')
        for c in plan[plan_key]:
            if c.get('known_exact_regression_diagnostic'):continue
            for role in ('half','mentor') if family=='TT553' else ('fallback','half','mentor'):
                path=folder/f"{c['index']:02}-{c['id']}-{role}.json.gz"
                if not path.exists():continue
                row=_read(path);pins[str(path)]=_hash(path)
                graded=row.get('graded');original=row.get('original')
                if graded is None:continue
                q=row['public_issued'];base=[];issued=[]
                for z in q:
                    actual=np.asarray(row['actions'][z['t']])
                    if not np.array_equal(actual,z['issued']):raise ValueError('An issued label is not the actual native command')
                    base.append(z['base']);issued.append(z['issued'])
                branches.append(dict(study=family,id=c['id'],role=role,leg=c['leg'],width=c['width'],
                    paid=graded['legal'],powered=graded['powered'],next_paid=graded['next_legal'],
                    original_paid=original['legal'],newly_paid=not original['legal'] and graded['legal'],
                    controls=len(row['actions']),public_owned_clocks=len(q),
                    materially_changed_clocks=int(sum(np.max(abs(np.array(a)-b))>.025 for a,b in zip(base,issued))),
                    actual_prefix_replay_controls=row['cut']['t'] if row.get('cut') else None,
                    source=str(path)))
    return branches,pins


def main():
    start=process_time();a,pins=sensitivity();b,pins2=inventory();ROOT.mkdir(exist_ok=True)
    out=dict(schema='tt563_pre_native_archive_evidence_v1',optical_action_sensitivity=a,achieved_banks=b,
        counts=dict(sources_with_both_optical_and_actual_body=len(a),archived_branches=len(b),
            unique_receipt_parents=len({r['id'] for r in b}),newly_paid_branches=sum(r['newly_paid'] for r in b),
            paid_branch_public_clocks=sum(r['public_owned_clocks'] for r in b if r['paid']),
            failed_branch_public_clocks=sum(r['public_owned_clocks'] for r in b if not r['paid']),
            by_study=dict(Counter(r['study'] for r in b))),
        pins={str(Path(__file__)):_hash(Path(__file__)),**pins,**pins2},cpu_s=process_time()-start,new_native_controls=0,
        limits='Sensitivity is factual-body optical/action disagreement, not a native alternative outcome. '
            'Archive commands were physically paid or failed under original30Hz; pairing a new60Hz view to paid actions supplies a valid attained label, '
            'not proof that this is the best earlier action with better information. Whole-source release holdouts and actual native comparisons remain necessary.')
    _write(ROOT/'archive-check.json',out);print(out['counts']);print(a);print('CPU',out['cpu_s'])


if __name__=='__main__':main()
