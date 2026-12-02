"""Play one recorded-bank full TT381 benchmark from any genuine carried checkpoint."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt381_joint_height_opponent as law, tt381_joint_height_report as score
from .tt4_transfer_trial import _hash,_read,_write


def play(bank, out, opponent):
    p=law.seal();d=p['full_active'];G=law.G;plan=law.ROOT/'active-plan.json'
    if not str(out).endswith('.json.gz') or out==bank:
        raise ValueError('Provide an output .json.gz distinct from the input checkpoint')
    entrance=_read(bank); motors=G.weights(bank)
    if not entrance['rows'] or entrance['checkpoint_sha256']!=_hash(motors):
        raise ValueError('Expected the original complete carried JSON/NPZ pair')
    resumed=out.exists()
    if resumed:
        old=_read(out)
        if old['carry_sha256']!=_hash(bank) or any(r['tt381']['role']!=opponent for r in old['rows']):
            raise ValueError('Use a separate output checkpoint for each frozen policy and opponent')
    else:
        out.parent.mkdir(parents=True,exist_ok=True)
    select=law.draw if opponent=='mixed' else law.unaltered
    base=G.MP.play;cache=Counter()
    def measurements(f):
        if Path(f)!=G.FEEDS:raise ValueError('Different measured launch source')
        return {int(k):v for k,v in d['shots'].items()}
    def instrument(*a,**kw):
        r=base(*a,**kw);card=a[7];requests=r['placements']['requested']; tags=[]
        for q in requests:
            j=q['leg']; selected=select(card,j); tags.append(dict(leg=j,mode=selected))
            if q['portfolio']!=law.portfolio(card,j,selected):raise ValueError('Actual opponent was not the selected unchanged law')
        r['tt381']=dict(role=opponent,invitations=tags,upper_search=getattr(a[0].partner,'high_log',[]))
        return r
    with (law.coach(select,cache) if opponent=='mixed' else nullcontext(),law.h.old.base.native.driver.enabled(),
          patch.object(G,'checked',lambda:d),patch.object(G,'FORKS',()),patch.object(G,'CAP',d['cap']),
          patch.object(G.MP,'measured_launches',measurements),patch.object(G.MP,'play',instrument),
          patch.object(G.active,'Trace',law.Trace)):
        G.evaluate(role='tt381-'+opponent,plan=plan,path=out,source=bank,draw_count=law.N)
    played=law.h.finished(out,law.N); initial=entrance['rows'][-1]['memory']['after']
    if (played['cards']!=d['assessment'] or played['carry_sha256']!=_hash(bank) or played['mode']!='frozen' or
            played['plan_sha256']!=_hash(plan) or any(r['memory']!={'before':initial,'after':initial} for r in played['rows'])):
        raise ValueError('The benchmark must preserve the same original frozen policy through every actual point')
    with np.load(motors) as before,np.load(G.weights(out)) as after:
        if any(not np.array_equal(before[k],after[k]) for k in ('states','goals','tags')):
            raise ValueError('The frozen candidate unexpectedly wrote')
    stats=score.summary([score.ledger(c,r) for c,r in zip(played['cards'],played['rows'],strict=True)])
    result=dict(assignment_sha256=_hash(plan),bank_sha256=_hash(bank),tape_sha256=_hash(out),opponent=opponent,**stats)
    _write(out.with_suffix('').with_suffix('.summary.json'),result)
    print('TT381',opponent,'own',stats['own'],'far',stats['far'],'median',stats['median'],'at least five',stats['at_least_five'],flush=True)
    return result


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--opponent',required=True,choices=('ordinary','mixed'))
    cli.add_argument('--bank',required=True,type=Path,help='Existing genuinely acquired .json.gz checkpoint, with adjacent .npz')
    cli.add_argument('--out',required=True,type=Path,help='New or exactly resumable output .json.gz path')
    a=cli.parse_args();play(a.bank,a.out,a.opponent)
