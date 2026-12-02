"""Merge completed, isolated TT405 physical result workers in the original assignment order."""

from . import tt405_physical_batch as d
from .tt4_transfer_trial import _hash, _read, _write


def merge():
    p=d.seal(); a,b=(_read(f) for f in (d.COURSE,d.ROOT/'mixed-shard.json.gz'))
    expected=_hash(d.PLAN); saved={}
    if a['protocol']!=expected or b['protocol']!=expected:raise ValueError('Worker used a different physical assignment')
    if any(r['role']!='mixed' for r in b['games']):raise ValueError('Secondary worker returned out-of-scope results')
    for row in a['games']+b['games']:
        i=row['id']; old=saved.get(i)
        if old and {k:v for k,v in old.items() if not k.endswith('_s')}!={k:v for k,v in row.items() if not k.endswith('_s')}:
            raise ValueError(f'Duplicate workers disagreed on actual learned data for {i}')
        saved.setdefault(i,row)
    if set(saved)!={i['id'] for i in p['roster']}:raise ValueError('Resume all original source areas before merging')
    out=dict(protocol=expected,games=[saved[i['id']] for i in p['roster']]); _write(d.COURSE,out)
    return out


if __name__=='__main__':merge()
