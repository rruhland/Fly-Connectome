import json
import numpy as np
from scripts.continual import reply_contrast as c


def test_antisymmetry_and_empty():
    x = np.arange(6.)
    history = [(x,np.arange(7.))]
    np.testing.assert_array_equal(c.predict([],x,'cold'),np.zeros(7))
    np.testing.assert_allclose(c.predict(history,x,'carry'),-c.predict(history,-x,'carry'))


def test_first_example_never_trains_itself_and_panels_reset():
    rows = json.loads((c.ROOT/'results.json').read_text())['rows']
    practice = [c.example(r) for r in rows if r['status']=='paired' and r['study']<1000]
    assert len(practice)==36
    for study in (1102,1099):
        group = [r for r in rows if r['study']==study and r['status']=='paired']
        before = [r['pred'] for r in group]
        c.evaluate(practice,group)
        assert before==[r['pred'] for r in group]
        assert before[0]['cold']==[0.]*7 and before[0]['carry']==before[0]['fixed']
