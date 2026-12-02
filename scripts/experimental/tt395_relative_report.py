"""Create matched full-point and unchanged incoming flight counterfactuals."""
from pathlib import Path

from . import tt395_relative_policy as study, tt391_residual_report as older
from .tt381_joint_height_report import ledger, summary
from .tt4_transfer_trial import _read, _write, _hash

FOREST=Path('artifacts/tt396_direct_forest')


def run():
    p=study.seal();rows={};pins={}
    for role in study.ROLES:
        sources=older.paths(role)
        sources.update(relative=study.ROOT/(role+'-mixed.json.gz'),
                       mixed_taught=study.mixed.ROOT/('learner-'+role+'.json.gz'))
        if (FOREST/(role+'.json.gz')).exists():
            sources['forest']=FOREST/(role+'.json.gz')
        d={k:study.LAW.h.finished(v,study.LAW.N) for k,v in sources.items()}
        q=d['relative']; cards=q['cards']
        if any(o['cards']!=cards for o in d.values()):
            raise ValueError('Role has mismatched physical release/opponent assignments')
        meters=[]
        for r in q['rows']:
            x=r['tt386']; calls=x['readouts']
            if (x['policy_sha256']!=p['policy_sha256'] or
                x['controls']!=calls.get('visible',0)+calls.get('raw_unseen',0) or
                r['searches'] or r['planner'] or x['runtime_training_only_observer'] or x['candidate_rollouts']):
                raise ValueError('A reported point failed the no-planner, causal-command check')
            meters.append(dict(id=r['shot']['id'],counts=calls['physical_residual_active'] if 'physical_residual_active' in calls else 0,
                               controls=x['controls'],process_cpu_per_command=x['decisions_after_camera_cpu_s']))
        stats={k:summary([ledger(c,r) for c,r in zip(cards,o['rows'],strict=True)]) for k,o in d.items()}
        comparisons={k:older.paired(o,q) for k,o in d.items() if k!='relative'}
        rows[role]=dict(stats=stats,comparisons=comparisons,causal_control_meters=meters)
        pins.update({str(v):_hash(v) for v in sources.values()})
        for k,r in stats.items():
            print(role,k,'own/far',r['own'],r['far'],'median',r['median'],'>=5',r['at_least_five'],'all',r['scores'] if 'scores' in r else '',flush=True)
    _write(study.ROOT/'results.json',dict(protocol_sha256=_hash(study.PLAN),physical_tapes=pins,roles=rows))
    return rows


if __name__=='__main__':
    run()
