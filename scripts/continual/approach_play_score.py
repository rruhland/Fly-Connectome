"""Rebuild each proposed command, lateral prediction, and change on the full history."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from . import approach_play as run,edge_play_score as archived,edge_play,early_control
from .approach_play import ROOT,ROLES
from .edge_play_score import edge_track,STEP,blend,earlier


def lateral(note,y,u,before,reverse):
    v = np.sign(y)*np.interp(abs(y),[.020,.030],[0.,2.])*(1 if reverse else -1)
    return y,v,np.full(3,v)


def commands(r):
    model = json.loads(blend.BANK.read_text())
    eye = edge_track.Track(r['delay_ms']*.001)
    old = origin = np.array(r['prefix']['origin'][1:4])/STEP
    delta = np.zeros(3)
    actions = []
    for t in r['trace']:
        n = t['readout']
        x = blend.old.point(t,old,origin,delta,None)
        m = t['blend']
        assert (m is None)==(x is None)
        u = old-origin
        low,high = np.maximum(-34,u-8),np.minimum(34,u+8)
        def bound(v):
            return np.clip(np.floor(v+.5),low,high)
        b = bound(u+np.array(n['change'])/STEP if n else .75*u)
        if x:
            alpha = blend.fraction(t['effect']['ratio'],'fresh',model)
            change = blend.old.increment(x,True)
            np.testing.assert_allclose(x,m['x'],atol=1.e-10,rtol=0)
            assert abs(alpha-m['alpha'])<1.e-10
            np.testing.assert_allclose(change,m['change'],atol=1.e-9,rtol=0)
            np.testing.assert_array_equal(b,np.asarray(m['b'])/STEP)
            b = bound(b+alpha*(bound(u+change)-b))
        y = eye.observe(t['obs']).get('track')
        side = t['side']
        active = bool(n and y is not None and abs(y)>.02 and 5<=n['h']<=8)
        assert active==bool(side),(r['seed'],t['i'],y,n and n['h'],side)
        if active:
            pred,target,extra = lateral(n,y,u,b,r['role']=='reverse')
            np.testing.assert_allclose([pred,target,y],[side[j] for j in ('predicted','target','y')],atol=1.e-9,rtol=0)
            np.testing.assert_array_equal(b,np.array(side['before'])/STEP)
            actual = bound(b+extra)
            np.testing.assert_array_equal(actual,np.array(side['after'])/STEP)
            assert max(abs(actual-b))<=2
            effective = np.clip(actual+origin,-34,34)-np.clip(b+origin,-34,34)
            if np.any(effective):
                actions.append(dict(i=t['i'],y=y,extra=effective.tolist(),h=n['h'],pred=pred,target=target))
            b = actual
        now = np.array(t['issued'][1:4])/STEP
        if n or x:
            np.testing.assert_array_equal(now,np.clip(origin+b,-34,34))
        delta,old = now-old,now
    return actions


def verify(g):
    with patch.multiple(archived,run=run,ROOT=ROOT,ROLES=ROLES,commands=commands):
        return archived.verify(g)


def first_loss(r):
    if r['write'] is None:
        return 'denied'
    if all(r['active'][1:]) and r['end']=='edge':
        return 'edge'
    return 'weak' if not all(r['active'][1:]) else 'open'


def main():
    src = early_control.ROOT/'results.json'
    old = edge_play.ROOT/'results.json'
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),ROOT/'PROTOCOL.md',
             src,old,*[run.path(g) for g in range(4)]}
    for p in (src,old):
        files.update(map(Path,json.loads(p.read_text())['pins']))
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',run.LEVEL):
            return summary(*args)
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(run,ROLES,verify,files,dict(balanced=run.prior,track=edge_play),'blend')
    with patch.multiple(archived,run=run,ROOT=ROOT,ROLES=ROLES,commands=commands):
        archived.finish()
    dest = ROOT/'results.json'
    d = json.loads(dest.read_text())
    for k,s in d['statistics'].items():
        s['interruptions'] = {tag:[r['seed'] for r in d['groups'][k] if first_loss(r)==tag]
                              for tag in ('denied','edge','weak','open')}
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
