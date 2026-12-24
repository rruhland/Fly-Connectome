import json
from scripts.continual import opening_information_score as audit


def test_reproduces_status_and_gains():
    data=json.loads((audit.study.ROOT/'results.json').read_text())
    g,h=audit.load(False)
    assert dict(audit.grade(g),groups=g,hashes=h)==data
    assert data['priority']==['aim','response']
    assert data['scores']['flex']['triple']==11
    assert data['scores']['public']['post']==2


def test_same_input_without_saved_teacher_or_future():
    study=audit.study
    for i in range(4):
        for _,ref,_,role,plan in study.cases(i):
            if role!='public':
                continue
            j=plan['start']
            trace=ref['trace']
            prefix=[t['issued'][1:4] for t in trace[:j]]
            request={k:trace[j]['readout'][k] for k in ('aim','h','demand')}
            assert study.solve(**study.visible(prefix,request))==plan
