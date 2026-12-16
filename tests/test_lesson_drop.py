import numpy as np
from scripts.continual import lesson_drop as job,lesson_drop_score as audit


def test_transfer_excludes_mount_and_award_labels():
    note = dict(angle=.094,z=[.1]*9+[-.8],error=[-.3,.01,.5])
    out = job.offsets(note)
    assert list(out)==list(job.ROLES)
    assert out==job.offsets(dict(note,won=False,mount=-.1))
    np.testing.assert_allclose(list(out.values()),[0,.06,.065,.094,.12])
    assert not any(job.offsets(dict(angle=0.,z=[0.]*10,error=None)).values())


def test_complete_releases_and_gates():
    d = job._read(job.ROOT/'results.json')
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    assert len({(r['mount'],r['profile'],r['won']) for r in d['rows']})==len(d['rows'])==8
    for k in job.ROLES:
        if k!='wrist':
            assert d['tests'][k]==audit.compare(d['rows'],'wrist',k)
        s = d['stats'][k]
        assert s['flights']==sum(r['trials'][k]['score'] for r in d['rows'])
        assert s['full']==sum(r['trials'][k]['ticks']==120 for r in d['rows'])
        assert all(r['trials'][k]['view']=='wrist' for r in d['rows'])
