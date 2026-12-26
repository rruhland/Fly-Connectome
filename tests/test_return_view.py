from copy import deepcopy
import numpy as np

from scripts.continual import return_view as view


def flight():
    return [view.lens.Mark(i*32.-10.,i*32.,z,float(i)/3)
            for i,z in enumerate((11,11,10,8,5,2,3,4,5,4,3,1,2),-2)]


def test_earliest_forecast_requires_confirmation_and_is_prefix_causal():
    f = flight()
    assert view.feature(f[:6],'rise') is None
    assert view.feature(f,'rise')==view.feature(f[:7],'rise')
    assert view.feature(f,'next')==view.feature(f[:8],'next')
    assert view.feature(f[:7],'next') is None
    assert view.example(7,f)['label']['dx']==f[10].dx


def test_occluded_packet_prevents_pretending_two_images_are_adjacent():
    f = flight()
    f[6] = view.lens.Mark(f[6].frame, f[6].read, None, None)
    assert view.feature(f,'rise') is None
    assert view.feature(f,'grant') is not None


def test_current_label_can_only_change_next_forecast():
    a = [view.example(i,flight()) for i in range(3)]
    b = deepcopy(a)
    b[1]['label']['dx']+=4
    model = dict(w=np.zeros(12))
    for g in a,b:
        view.forecast(g,model,'rise')
    assert a[1]['stages']==b[1]['stages']
    def predictions(data):
        return data[2]['stages']['rise']['predictions']
    assert predictions(a)['frozen']==predictions(b)['frozen']
    assert np.isclose(predictions(b)['online']-predictions(a)['online'],4/3)
