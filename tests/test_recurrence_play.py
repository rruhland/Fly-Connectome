from collections import Counter

from scripts.continual import recurrence_play_score as study


def test_schedule_and_score():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds']).items())
    for k,v in d['groups'].items():
        assert Counter(r['category'] for r in v)=={'cold':4,'return':13,'repeat':15,'new':8}
        for r in v:
            j = r['offer']
            assert r['category']==study.category(study.SCHEDULE[r['group']],j)
            source = r['cue']['source']
            if source is not None:
                assert 0<=source<j
                if k!='relay':
                    assert v[10*r['group']+source]['feedback']
    for u in study.ROLES[1:]:
        assert any(u in r['windows'] and r['offer']==9 for r in d['groups'][u])
        assert not d['checks'][u]['permission']
