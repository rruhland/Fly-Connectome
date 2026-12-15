"""CL082. Account for every nominal win lost on the perturbation grid."""
from pathlib import Path
import numpy as np
from .contact_band import p,b,ROOT,DATA,ROLES,SHIFTS,_read,_write,digest


def grade(win,hit,forward):
    assert not (win&~forward).any() and not (forward&~hit).any()
    original = win[:,4:5]
    lost = original&~win
    missing = lost&~hit
    stalled = lost&hit&~forward
    failed = lost&forward
    assert np.array_equal(missing|stalled|failed,lost)
    count = int(lost.sum())
    return dict(contact=hit.sum(0).tolist(),forward=forward.sum(0).tolist(),
                wins=win.sum(0).tolist(),each=win.sum(1).tolist(),nominal=int(original.sum()),
                endpoints=int(win[:,[0,4,8]].all(1).sum()),robust=int(win.all(1).sum()),
                lost=count,miss=int(missing.sum()),stalled=int(stalled.sum()),forward_fault=int(failed.sum()),
                gained=int((~original&win).sum()),transitions=(win[:,1:]!=win[:,:-1]).sum(1).tolist())


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==h for k,h in meta['pins'].items())
    with np.load(DATA) as f,np.load(p.DATA) as g,np.load(b.DATA) as old:
        d = dict(f)
        ix = d['index']
        panel = old['index'][ix,0]
        np.testing.assert_array_equal(ix,np.flatnonzero(g['active']))
        win = d['win']
        np.testing.assert_array_equal(win[:,4],g['win'][ix,:3])
        np.testing.assert_array_equal(win[:,4,:,None]&win[:,[0,8]].transpose(0,2,1),g['stress'][ix,:3])
        np.testing.assert_allclose(d['approach'][:,4],g['approach'][ix,:3],atol=1e-10,rtol=0)
    hit = d['approach'][...,18]>0
    forward = hit&(d['departure'][...,3]>0)
    groups = {}
    for name,m in [('all',panel>=0),('cl048',panel==0),('cl064',panel==1)]:
        groups[name] = {role:grade(win[m,:,k],hit[m,:,k],forward[m,:,k]) for k,role in enumerate(ROLES)}
        groups[name]['indices'] = ix[m].tolist()
    r = groups['all']['full']
    # Exploratory only. TT2032 in-plane distance is unavailable to the player.
    a = d['approach'][:,:,2]
    radial = 1000*np.linalg.norm(np.cross(a[:,:,1:4]-a[:,:,4:7],a[:,:,7:10]),axis=-1)
    orig = win[:,4:5,2]
    fail = orig&~win[:,:,2]
    masks = dict(nonforward=fail&hit[:,:,2]&~forward[:,:,2],forward=fail&forward[:,:,2],
                 paid=orig&win[:,:,2])
    radius = {k:dict(n=int(m.sum()),range_mm=np.percentile(radial[m],[0,50,100]).tolist())
              for k,m in masks.items() if m.any()}
    return dict(groups=groups,exploratory_radius=radius,contact_loss=bool(r['lost'] and 2*r['miss']>=r['lost']),
                reliable=bool(2*r['robust']>=r['nominal']),cpu=meta['cpu'],trials=win.size,
                mm=(SHIFTS*1000).tolist(),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in (ROOT/'checks.json',Path(__file__))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['trials'],d['contact_loss'],d['reliable'])
    for label,g in d['groups'].items():
        for role in ROLES:
            print(label,role,{k:v for k,v in g[role].items() if k not in ('contact','forward','each','transitions')})
