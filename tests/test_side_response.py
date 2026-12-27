"""CL1797. Photometric invariants, causal update and challenge regressions."""
import json
import numpy as np
import pytest

from scripts.continual import side_response as fit


@pytest.mark.parametrize('p',[1.,2.2])
def test_sphere_shading_is_not_background(p):
    ball = np.array([12.,112.,221.])
    bg = np.array([[[150.,160.,170.]]])
    scene = 255.*(.45*(bg/255.)**p+.55*.68*(ball/255.)**p)**(1./p)
    fill,mask = fit.mass(scene,bg,ball,p)
    np.testing.assert_allclose(fill,.55,atol=1.e-5)
    assert mask.all()


def test_recover_exponent_from_a_mixture():
    c = np.array([14.,112.,225.])
    b = np.tile([172.,170.,158.],(20,1))
    weight = np.linspace(.15,.85,len(b))[:,None]
    x = ((1.-weight)*b**2.2+weight*c**2.2)**(1./2.2)
    loss = [np.mean(fit.chord(x,b,c,q)) for q in fit.POWERS]
    assert fit.POWERS[np.argmin(loss)]==2.2


def test_every_substitution_gets_same_prior():
    from scripts.continual import side_realism
    for i in side_realism.CASES:
        data = json.loads((fit.ROOT/f'trial-{i}.json').read_bytes())
        for record in data['records']:
            for values in record['cameras'].values():
                assert all(b['online']['weight']==values['genuine']['online']['weight'] for b in values.values())
                assert all(b['online']['area']==values['genuine']['online']['area'] for b in values.values())


def test_adaptation_did_not_pass():
    d = json.loads((fit.ROOT/'results.json').read_bytes())
    assert not d['advance']
    assert [d['aggregate'][k]['correct'] for k in fit.ROLES]==[12,8,8]
    assert d['cameras']['shaded']['online']['drops']['fallback_substitutions']=={'right':1}
