"""Compare the exact same learned decoder acting with and without the incumbent blend."""
from collections import Counter

import numpy as np

from . import tt430_motor_authority as experiment
from .tt4_transfer_trial import _hash, _read, _write


def summarize():
    result={}
    bench=experiment.broad
    for stage in ('broad','narrow'):
        paths=[bench.ROOT/(stage+'-final.json.gz'),experiment.ROOT/(stage+'-full.json.gz')]
        pair=[_read(p) for p in paths]
        cards=bench.seal()['decks'][stage]['assessment']
        if any(tape['cards']!=cards or len(tape['rows'])!=len(cards) for tape in pair):
            raise ValueError('Different or incomplete assessment')
        vectors=[]; roles=[]; flips=Counter()
        for tape,model in zip(pair,(experiment.MODEL,experiment.FULL),strict=True):
            rows=tape['rows']
            if any(r['tt386']['policy_sha256']!=_hash(model) or r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] or r['tt386']['runtime_training_only_observer'] for r in rows):
                raise ValueError('Unexpected controller or teacher')
            own=np.array([r['score']['learner'] for r in rows]); far=sum(r['score']['opponent'] for r in rows)
            roles.append(dict(own=int(own.sum()),far=far,median=float(np.median(own)),zero=int(sum(own==0)),five=int(sum(own>=5)),max=int(max(own))))
            vectors.append(own)
        details=[]
        for r,s in zip(pair[0]['rows'],pair[1]['rows'],strict=True):
            a,b=[z['placements']['delivered'] for z in (r,s)]
            same=bool(a and b and experiment.recurrent.assay.wider.recovery.arrival(r['events'],a[0])==experiment.recurrent.assay.wider.recovery.arrival(s['events'],b[0]))
            paid=[bool(a[0]['near_landed']) if a else None,bool(b[0]['near_landed']) if b else None]
            if same:
                flips[str(tuple(paid))]+=1
            details.append(dict(id=r['shot']['id'],same=same,opening=paid,score=[r['score']['learner'],s['score']['learner']]))
        d=vectors[1]-vectors[0]
        result[stage]=dict(blended=roles[0],full=roles[1],improved=int(sum(d>0)),shortened=int(sum(d<0)),ties=int(sum(d==0)),exact_openings=dict(flips),games=details)
        print(stage,roles,dict(flips))
    _write(experiment.ROOT/'results.json',result)


if __name__=='__main__':
    summarize()
