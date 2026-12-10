"""Close the fixed course without confusing an unqualified role with a score."""
from pathlib import Path

from . import tt573_whole_games as W
from .tt4_transfer_trial import _read,_write,_hash


def main():
    W.report();R=W.ROOT;z=_read(R/'whole-results.json');expanded=_read(R/'expanded-results.json')
    endpoint=_read(W.ENDPOINTS);first=_read(R/'first-stage-results.json')
    fits=_read(W.fit.MODEL);proof=_read(R/'whole-signed-witness.json')
    baseline=[_read(R/'whole'/f'clock-tt553-{i}-fresh.json')for i in range(2)]
    candidate=[_read(R/'whole'/f'clock-outcome-{i}-both.json')for i in range(5)]
    z['role_status']=dict(tt553='complete original fresh; verified older baselines reused',
        outcome='complete24fresh+12old; primary broad/retention goal fails',
        effect='not admitted, not physically assessed and not a zero-return score')
    z['frozen_endpoints_sha256']=_hash(W.ENDPOINTS)
    z['training_summary']=expanded['summary']
    z['overall_pass']=False
    z['reason']='Fresh total improves but median/zeros and old skills regress. No promotion or parameter variant.'
    stages=dict(first_main=first['costs']['main_cpu_s'],first_signed=first['costs']['signed_replay_cpu_s'],
        expanded_main=expanded['costs']['cpu_s'],expanded_fit=fits['cpu_s'],
        fresh_stock_workers=sum(r['cpu_s']for r in baseline),candidate_workers=sum(r['cpu_s']for r in candidate),
        whole_signed=proof['cpu_s'])
    z['costs']=dict(measured_cpu_s=stages,measured_cpu_total_s=sum(stages.values()),
        physical_prefix_suffix_and_duplicate_controls=first['costs']['suffix_controls']+first['costs']['duplicate_zero_controls']+
            first['costs']['signed_full_prefix_and_suffix_controls']+
            sum(_read(p)['cut']['t']for pat in ('prefix-??.json','held-prefix-??.json')for p in R.glob(pat))+
            expanded['costs']['actual_suffix_controls']+expanded['costs']['prefix_controls']+expanded['costs']['duplicate_zero_controls']+
            sum(v['controls']for stage in ('fresh','old')for role in ('outcome',)for v in [z['summary'][stage][role]['all']])+
            z['summary']['fresh']['tt553']['all']['controls']+sum(v['controls']for v in proof['proofs']),
        excluded='Initial small chooser fitting and cheap reporting were not independently timed; '
            'TT579 auxiliary offline costs are reported in its separate scope. Historical old stock '
            'baselines and root independent witnesses are not charged again. No unmeasured cost is called zero.')
    z['proofs']=dict(first_stage=str(R/'signed-witness.json'),whole=str(R/'whole-signed-witness.json'),
        incoming_rounding=str(R/'incoming-rounding-audit.json'))
    _write(R/'whole-results.json',z)
    print('TT573 final cost',z['costs'],flush=True)


if __name__=='__main__':main()
