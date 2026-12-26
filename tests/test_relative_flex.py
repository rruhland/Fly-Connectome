import json
from pathlib import Path
import subprocess
import numpy as np

from scripts.continual import relative_flex as flex,surface_slide as slide,soft_turn


def test_missing_observations_leave_the_response_unchanged():
    w = np.zeros(len(flex.GRID))
    w[4] = .4
    model = flex.Flex(w)
    old = model.model()
    ticks = [[j/30,[0.,0.,0.],True] for j in range(30)]
    frames = [[j/30,j/30,[310.,300.,76.],None] for j in range(30)]
    assert flex.clock(ticks,frames)==([],None)
    assert flex.latent_age(ticks,frames,old) is None
    assert not model.learn(ticks,frames,40,False)
    assert model.model()==old and model.lessons==0


def test_stale_or_broken_history_is_ignored():
    q = [[np.sin(j/3),0,0] for j in range(30)]
    t = np.arange(30)/30
    frames = [[s,s,[300.,250.,73.],None] for s in t]
    ticks = list(zip(t,q,[True]*len(q)))
    b = flex.Flex(np.zeros(len(flex.GRID)))
    assert not b.learn(ticks[:5]+ticks[12:],frames,40,False)
    assert not b.learn(ticks,frames,None,False)
    assert b.lessons==0


def test_slide_projection_protects_pitch_and_lift():
    w = np.random.default_rng(8).normal(size=(3,8))
    h = 3.3
    d = slide.direction(w,h)
    lag = h-np.arange(len(d))
    p = np.clip(lag[:,None]-np.arange(8),0,1)@w.T
    v = np.stack([np.interp(lag-.5,np.arange(-1,9),np.r_[0.,a,0.]) for a in w],axis=1)
    assert abs(np.sum(p*d))<1.e-8
    assert abs(np.sum(v*d*flex.TANGENT[1]))<1.e-8
    assert np.sum(v*d*flex.TANGENT[0])>0


def test_turn_limit_all_permitted_previous_and_requested_increments():
    path = './'+str(Path(soft_turn.__file__).with_suffix('.cjs').resolve().relative_to(Path.cwd()))
    js = """
    const {soften}=require(process.argv[1]);
    const step=360/4096,results=[];
    for(let v=-8;v<=8;v++)for(let u=-8;u<=8;u++){
      const y=soften([step],[step*v],[step*(1+u)])[0]/step-1;
      results.push([v,u,y]);
    }
    console.log(JSON.stringify(results));
    """
    rows = json.loads(subprocess.check_output(['node','-e',js,path]))
    assert len(rows)==17**2
    for v,u,y in rows:
        assert min(u,0)<=y<=max(u,0) and abs(y-v)<=8
        assert y==max(v-8,min(v+8,u))
