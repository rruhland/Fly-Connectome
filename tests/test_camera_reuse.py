"""CL1799. Separate retained area and exponent and test restoration."""
import json

from scripts.continual import camera_reuse as sim


def example():
    m = dict(area=1.,center=[7.,8.])
    return dict(key=[12.,112.,224.,20.],count=0,w=[0.]*5,bank=[[] for _ in range(5)],marks=[None]*3+[m,None])


def prior():
    p = example()
    p['count'] = 1
    p['w'] = [7.,5.,3.,1.,2.]
    p['bank'][3] = [1.]
    return p


def test_deletion_controls():
    x = example()
    for name in ('carry','retrieve'):
        assert sim.measure(x,[prior()],name)['center']==[7.,8.]
    for name in ('no_area','no_curve','reset'):
        assert sim.measure(x,[prior()],name)['center'] is None


def test_current_lesson_wins():
    x = prior()
    x['w'][0] = 0.
    assert sim.measure(x,[prior()]*3,'carry')['power']==1.
    x['bank'][3] = [1.5]
    x['w'][0] = 9.
    assert sim.measure(x,[prior()]*3,'carry')['center'] is None


def test_evaluation_independent_of_later_films():
    data = [json.loads((sim.ROOT/f'trial-{i}.json').read_bytes()) for i in range(28)]
    for k in ('carry','restart','retrieve'):
        full = sim.run(data,k,2,True)
        assert full[:24]==sim.run(data[:8],k,2,True)
        assert [full[j]['scene'] for j in (0,24,48)]==['shaded','original','shaded']


def test_full_score_and_uninterrupted_diagnostic():
    data = [json.loads((sim.ROOT/f'trial-{i}.json').read_bytes()) for i in range(28)]
    d = json.loads((sim.ROOT/'results.json').read_bytes())
    assert sim.panel(data,True)==d['switch']
    assert sim.panel(data,False)==d['constant']
    assert d['constant']['restart']==d['constant']['carry']
