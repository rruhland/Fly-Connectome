import numpy as np
from scripts.continual.single_drop import ROOT,corrections,digest,_read
from scripts.continual.single_drop_score import summary,metrics


class Vision:
    def predict(self,x):
        return .11


def test_no_packet_fallback():
    amounts = corrections(None,np.zeros((288,384,3),dtype=np.uint8),Vision())
    assert amounts==dict(write=0.,zero=0.,sign=0.,vision=.11)


def test_all_paired_flights():
    r = _read(ROOT/'results.json')
    assert all(digest(k)==v for k,v in r['pins'].items())
    assert r['advance'] and r['faults_help']
    for i,row in enumerate(r['rows']):
        for k,v in row['trials'].items():
            assert metrics(_read(ROOT/f'{i}-{k}.json.gz'))==v
    assert summary(r['rows'])==r['all']
    assert all(summary([v for v in r['rows'] if v['panel']==j])==p for j,p in enumerate(r['panels']))
    assert r['groups']['fault']['n']==6
