"""CL066. Check the link bound, simultaneous motion response and earned returns."""
from pathlib import Path
import numpy as np
from . import arc_lift as a
from .live_score import _read,_write,digest


def report():
    from scripts.experimental.tt1065_rotary_transfer import Arm
    arm = Arm()
    meta = _read(a.ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(a.DATA) as f,np.load(a.b.DATA) as g:
        d,original = dict(f),dict(g)
    ix = d['index']
    np.testing.assert_array_equal(ix,np.flatnonzero(original['forecast'][:,1]>1.04))
    assert len(ix)==18
    raised = original['approach'][ix,1]
    above = original['win'][ix,1]
    robust = original['stress'][ix,1].all(1)
    deficit = 1000*a.deficit(arm,raised[:,10:15])
    win = d['win']
    stable = d['stress'].all(2)
    assert not (stable&~win).any()
    np.testing.assert_array_equal(win[:,0],original['win'][ix,0])
    np.testing.assert_array_equal(stable[:,0],original['stress'][ix,0].all(1))
    obs = d['approach']
    hit = obs[:,:,18]>0
    forward = hit&(d['departure'][:,:,3]>0)
    assert np.all(~win|forward)
    # Last common full reading strictly before the earliest approach, even for misses.
    tick = np.minimum(31,np.ceil(np.nanmin(obs[:,:,0],axis=1)*60-1.e-8).astype(int)-1)
    assert (tick>0).all()
    q = d['encoder'][np.arange(len(ix)),:,tick]
    assert np.isfinite(q).all()
    pose = arm.pose(q.reshape(-1,5)).reshape(len(q),-1,6)
    shift = 1000*(pose[:,:,:3]-pose[:,:1,:3])
    degrees = np.rad2deg(np.arccos(np.clip((pose[:,:,3:]*pose[:,:1,3:]).sum(2),-1.,1.)))
    def score(mask):
        return dict(n=int(mask.sum()),**{k:v[mask].sum(0).tolist() for k,v in
               [('win',win),('stable',stable),('contact',hit),('forward',forward),
                ('overlap',robust[:,None]&stable),('also_raised',above[:,None]&win)]},
               gained=[ix[mask&v&~win[:,0]].tolist() for v in win.T],
               lost=[ix[mask&~v&win[:,0]].tolist() for v in win.T])
    panels = [score(original['index'][ix,0]==j) for j in range(2)]
    total = score(ix>=0)
    s = total['stable']
    good = bool(s[4]>=s[0]+3 and s[4]>s[1] and
        all(p['stable'][4]>p['stable'][0] and p['win'][4]>p['win'][0] for p in panels))
    return dict(panels=panels,total=total,roles=list(a.ROLES),advance=good,prior_edge=s[4]>s[3],
              deficit_mm=deficit.tolist(),raised_winners=ix[above].tolist(),
              deficit_wins_mm=np.percentile(deficit[above],[0,50,100]).tolist(),
              advance_ticks=float(np.median(d['advance'])),ticks=tick.tolist(),
              median_shift_mm=np.median(shift,axis=0).tolist(),angular_change_deg=np.median(degrees,axis=0).tolist(),
              shifted_up=(shift[:,:,2]>0).sum(0).tolist(),indices=ix.tolist(),stable_indices=[ix[v].tolist() for v in stable.T],
              trials=int(win.size+2*win.sum()),cpu=meta['cpu'],
              pins={str(f):digest(f) for f in (a.ROOT/'checks.json',Path(__file__).resolve().relative_to(Path.cwd()))})


if __name__=='__main__':
    d = report()
    _write(a.ROOT/'results.json',d)
    print(d['advance'],d['cpu'],d['trials'],d['total'])
    print(d['deficit_wins_mm'],d['advance_ticks'],np.round(d['median_shift_mm'],1),
          np.round(d['angular_change_deg'],2),d['shifted_up'])
