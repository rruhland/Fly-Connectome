import gzip
import json
import numpy as np

from scripts.continual import revisit_credit as job


def test_first_and_middle_are_distinct():
    bank = [(j,np.full(24,float(j))) for j in range(4)]
    for i in range(10):
        assert np.all(job.choose('early',bank,-1,i)==(1.5 if i<6 else -1))
        assert np.all(job.choose('late',bank,-1,i)==(-1 if i<6 else 1.5))
        assert np.all(job.choose('middle',bank,-1,i)==7.5)
        assert np.all(job.choose('last_only',bank,-1,i)==9.)


def test_paired_history():
    records = json.loads(gzip.decompress((job.ROOT/'results.json.gz').read_bytes()))
    before = json.loads(gzip.decompress((job.mem.ROOT/'results.json.gz').read_bytes()))
    for r,q in zip(records['rows'],before['rows'],strict=True):
        assert r['log']['address']['keys']==q['table']['address']['keys']
        assert bool(r['actions'])==(r['offer']>=4)
        if not r['actions']:
            continue
        t = r['actions']
        assert t['address']['commands']==q['table']['address']['commands']
        assert t['last_only']['commands']==list(t.values())[-1]['commands']
        if r['active']:
            j = r['start']+6
            assert t['early']['commands'][:j]==t['first']['commands'][:j]
            assert t['late']['commands'][:j]==t['address']['commands'][:j]
