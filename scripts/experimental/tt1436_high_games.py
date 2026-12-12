"""Continue the TT1435 high center intervention through complete historical games."""
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import sys
import numpy as np
from . import tt1435_high_center as K, tt1396_marked_block as F, tt1397_block_witness as W
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1436_high_games')
H = F.H
PANELS = {'1286':K.C,'1366':K.S}


def design():
    ROOT.mkdir(exist_ok=True)
    for label,mod in PANELS.items():
        folder = ROOT/label
        folder.mkdir()
        files = [Path(m.__file__) for m in (K,mod,H,W)]
        files += [Path(__file__),K.ROOT/'summary.json',K.R.rotary.MODEL,mod.PLAN,mod.ROOT/'prior.json']
        p = _read(mod.PLAN)
        p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
        p.update(fixed=None,roles=['fixed'],method='Follow TT1435 with complete games on '
            'the two panels where a high block occurred. Same onset policy until '
            'first high camera cue. Replace the remaining motion only, withholding '
            'credit from displaced action. Carry ordinary memory independently. '
            'Historical controls and known outcomes on two isolated trials. '
            'Measure follow-on shots and lost earlier returns, no qualification.',
            gate='Require recovered return plus another legal follow-up and no lost '
            'opening. Otherwise no generalization claim.')
        _write(folder/'protocol.json',p)


class High(H.T.Select):
    start = None

    def step(self,j,x,q,prev,ref,limits):
        if self.start is None:
            u = super().step(j,x,q,prev,ref,limits)
            if not K.cue(x):
                return u
            self.start = j
            target = K.goal(self.arm,x)
            self.high = K.block(target,ref,limits,1)
        self.choice = dict(high_block=self.start,clock=None,slow=False)
        return self.high[j-self.start]


def run(label,slot):
    folder = ROOT/label
    plan = folder/'protocol.json'
    High.arm = K.R.rotary.Arm()
    with (patch.object(H.H,'S',PANELS[label].S),
          patch.multiple(H,ROOT=folder,PLAN=plan,INDICES=_read(plan)['indices'],Select=High)):
        H.run('fixed',slot)
        with patch.multiple(W,ROOT=folder/'replay',ROLES={'fixed':SimpleNamespace(ROOT=folder,PLAN=plan)}):
            W.witness('fixed')


def report():
    panels = {}
    for label,mod in PANELS.items():
        root = ROOT/label
        old,s = _read(mod.ROOT/'prior.json'),_read(root/'fixed.json')
        changed,visits = [],[]
        for i,(x,y) in enumerate(zip(old['files'],s['files'],strict=True)):
            prev,now = mod.ROOT/f'prior-{i:02}.json.gz',root/f'fixed-{i:02}.json.gz'
            assert _hash(prev)==x and _hash(now)==y
            a,b = _read(prev),_read(now)
            if [p['events'] for p in a['points']]!=[p['events'] for p in b['points']]:
                changed.append(i)
            for j,pt in enumerate(b['points']):
                for k,(w,c) in enumerate(zip(pt['windows'],pt['credit'],strict=True)):
                    h = (c['eligibility'] or {}).get('high_block')
                    assert h==next((l for l,z in enumerate(w['ticks']) if K.cue(z['x'])),None)
                    if h is None:
                        continue
                    prior = a['points'][j]
                    start = w['t']+h
                    assert prior['actions'][:start]==pt['actions'][:start]
                    assert prior['windows'][k]['ticks'][:h+1]==w['ticks'][:h+1]
                    after = [v['legal'] for v in pt['credit'][k+1:]]
                    visits.append(dict(i=i,leg=k,j=j,offset=h,prior=prior['credit'][k]['legal'],
                                       paid=c['legal'],after=after))
        witness = root/'replay/fixed.json'
        panels[label] = dict(prior=old['stats'],high=s['stats'],rate=s['coverage']['reply_rate'],
             changed=changed,visits=visits,replay=_hash(witness),steps=_read(witness)['commands'],
             summary=_hash(root/'fixed.json'))
    _write(ROOT/'summary.json',dict(panels=panels))
    print(panels)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
