import json
from scripts.continual import blade_evidence as study


def test_flags_and_marks_are_prefix_only():
    for r in study.play.read(study.joint_moments.ROOT/'part-3.json.gz'):
        reads,detections=study.public(r)
        full=study.observe(reads,detections,.06)
        cut=reads[31]['time']
        part=study.observe(reads[:32],detections,.06)
        assert part['marks']==[p for p in full['marks'] if p[0]<=cut]
        for k,t in full['flags'].items():
            assert part['flags'][k]==(t if t is not None and t<=cut else None)
        other=study.observe(reads,detections,.04)
        for k in ('nominal','interval'):
            assert full['flags'][k]==other['flags'][k]


def test_all_conditions_and_identical_prefixes():
    groups,hashes=study.load()
    data=json.loads((study.ROOT/'results.json').read_text())
    assert hashes==data['hashes'] and groups==data['groups']
    rows=sum(groups.values(),[])
    assert len({r['seed'] for r in rows})==16
    assert data['scores']['all']==study.summary(rows)
    assert not data['passed']
    for r in rows:
        if r['exact']:
            assert all(d['shared'] for d in r['deadlines'].values())
        for d in r['deadlines'].values():
            assert d['shared'] or d['gap'] is None
