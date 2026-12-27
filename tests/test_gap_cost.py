from pathlib import Path

from scripts.continual import drive_loop as _early  # Preload the historical sensor stack.
from scripts.continual import gap_cost_score as study


def test_original_and_clean_starts():
    d = study.pair.read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins'])))==d['pins']
    assert len(d['rows'])==24
    for i,r in enumerate(d['rows']):
        assert r['seed']==178401+i
        if i in study.job.IDS:
            assert r['proof']['removed']==0
            assert r['marks'][0] and (r['diff'] is None or r['diff']>=r['at'])
        else:
            assert r['clean']==r['prior']
    for key,n,quiet in [('prior',31,11),('clean',40,29)]:
        assert sum(r[key]['n'] for r in d['rows'])==n
        assert sum(r[key]['turns'] for r in d['rows'])==quiet
    assert [r['seed'] for r in d['rows'] if not r['prior']['n'] and r['clean']['n']]==list(range(178405,178409))


def test_no_mutation_of_legacy_masks():
    assert study.job.SIM.MISSING['one']==(0,)
    with study.job.clean():
        assert study.job.SIM.MISSING['one']==()
    assert study.job.SIM.MISSING['one']==(0,)
