"""Grade the stock-powered actual full games and all legal/failed deliveries."""
from . import tt402_exit_learning as t, tt402_exit_fit as f
from .tt381_joint_height_report import ledger, summary
from .tt391_residual_report import paired
from .tt4_transfer_trial import _hash, _read, _write


def summarize(stage,roles):
    p=t.seal();cards=p['decks'][stage]['assessment']; state={};stats={};meters={};tracks={}
    for k in roles:
        path=t.ROOT/f'{stage}-{k}.json.gz';d=t.LAW.h.finished(path,len(cards));tracks[str(path)]=_hash(path)
        if d['cards']!=cards:raise ValueError('Mismatched audited course')
        state[k]=d
        rows=d['rows']
        stats[k]=summary([ledger(c,r) for c,r in zip(cards,rows,strict=True)])
        meters[k]=[dict(release=c['id'],r=r['tt386']['readouts'],cpu_post_camera_s=r['tt386']['decisions_after_camera_cpu_s'])
                   for c,r in zip(cards,rows,strict=True)]
        if any(r['searches'] or r['planner'] for r in rows):
            raise ValueError('Only one closed-loop near motor command at each real control')
    pairs={k:paired(state['zero'],state[k]) for k in roles if k!='zero'}
    for k,a in stats.items():
        print(stage,k,'native total',a['total'],'median',a['median'],'own',a['own'],a['all'],flush=True)
    return dict(metrics=stats,comparison_vs_zero=pairs,causal_computation=meters,tapes=tracks)


def report():
    outcome=_read(f.FITTED)
    data=dict(protocol=_hash(t.PLAN),fit_sha256=_hash(f.FITTED),advance=outcome['advance'],
              practice=summarize('practice',t.STAGES['practice']))
    if outcome['advance']:
        if outcome.get('model_sha256')!=_hash(t.MODEL):raise ValueError('Played learned gain was not sealed')
        data['held']=summarize('held',t.STAGES['held'])
    else:data['held']='Unopened by the preassigned pedagogy feasibility rule'
    _write(t.ROOT/'results.json',data)


if __name__=='__main__':report()
