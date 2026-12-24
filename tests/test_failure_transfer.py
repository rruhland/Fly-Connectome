from scripts.continual import failure_transfer_score as study
from scripts.continual.flight_lessons_score import load


def test_cl984_independent_pairs():
    seen = set()
    for g in range(4):
        offers = list(study.run.offers(g))
        assert len(offers)==13 and offers[-1][0][1] is None
        for ((a,p,u), (b,q,v)) in zip(offers[:12:2], offers[1:12:2],strict=True):
            assert a[0]['seed'] not in seen and b[0]['seed'] not in seen
            seen.update((a[0]['seed'],b[0]['seed']))
            assert a[1]!=b[1] and a[2]*b[2]<0 and a[0]['flex']!=b[0]['flex']
            assert p[0]!=q[0] and p[1]!=q[1] and u[0]==v[0] and u[-1]==v[-1]
    assert len(seen)==48


def test_cl984_regrade_and_partition():
    d = load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits']).items())
    p = d['parts']
    assert p['failed']['n']==sum(p[k]['n'] for k in ('missed','zero','short'))
    assert p['success']['n']+p['failed']['n']==24
    for metric in ('pair','triple','all_active'):
        for key,other in [('failed','success'),('success','failed')]:
            name = 'failure_only' if key=='failed' else 'success_only'
            assert d['diagnostic'][name][metric]==p[key]['recall'][metric]+p[other]['fixed'][metric]
