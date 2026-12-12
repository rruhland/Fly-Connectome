"""Which of the rehearsal gains were observable in the live games?"""
from pathlib import Path
from . import tt1009_live_delay as L
from .tt4_transfer_trial import _read, _write, _hash


def audit():
    trial = _read(L.ROOT/'summary.json')
    training = _read(L.D.ROOT/'summary.json')
    assert trial['protocol']==_hash(L.PLAN)
    assert training['protocol']==_hash(L.D.PLAN)
    assert training['roles'][0]=='phase' and training['steps'][0]==-.20
    assigned = [(int(Path(job['f']).name.removesuffix('.json.gz').split('-')[-1]),job['j'],c['k'])
                for job in _read(L.D.T.PLAN)['jobs'] for c in job['cases']]
    assert len(set(assigned))==len(assigned)==53
    matched = []
    for row in trial['changes']:
        if row['direct']:
            idx = assigned.index((row['i'],row['j'],row['k']))
            before,after = row['paid']
            assert training['paid'][idx]==before
            expected = training['awards'][idx][0][0]
            matched.append(dict(game=row['i'],index=idx,prior=before,rehearsal=expected,live=after))
    def count(records,key):
        return dict(saved=sum(not r['prior'] and r[key] for r in records),
                    lost=sum(r['prior'] and not r[key] for r in records))
    both = sum(not r['prior'] and r['rehearsal'] and r['live'] for r in matched)
    return dict(cases=len(matched),predicted=count(matched,'rehearsal'),observed=count(matched,'live'),
                gains_confirmed=both,agreements=sum(r['rehearsal']==r['live'] for r in matched),
                matched=matched)


if __name__=='__main__':
    v = audit()
    _write(L.ROOT/'rehearsal.json',dict(source=_hash(L.ROOT/'summary.json'),audit=_hash(Path(__file__)),**v))
    print({k:s for k,s in v.items() if k!='matched'})
