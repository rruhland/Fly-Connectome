from scripts.continual.after_drop import ROOT,_read,digest
from scripts.continual.after_drop_score import contrast


def test_table_reuse_and_opponent_accounting():
    r = _read(ROOT/'results.json')
    assert all(digest(k)==h for k,h in r['pins'].items())
    for role,p in r['paired'].items():
        assert contrast(p['rows'])==p
        assert p['overall']['delta']==r['summary']['write']['total']-r['summary'][role]['total']
    assert r['reuse'] and r['paired']['zero']['fault']['net']==3
    for v in r['summary'].values():
        assert len(v['scores'])==v['outcomes']['arm_fault']==16
        assert v['replies'][0]+v['outcomes'].get('opponent_miss',0)==v['total']
