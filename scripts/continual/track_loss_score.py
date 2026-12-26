"""CL1288. Verify delivered marks, interrupted motion, controller state and contacts."""
import json
from pathlib import Path
from unittest.mock import patch

from . import elbow_play_score as parent, track_loss as run
from .elbow_play_score import earlier,sim,base


def inspect(row, mode):
    trace = row['trace']
    first = next((t['obs']['now'] for t in trace if t['started']),None)
    assert row.get('activation',first)==first
    start = next((t['obs']['now'] for t in trace if t['stopped']),None)
    removed = {a['stamp'] for a in row.get('interrupted',[])}
    if first is None:
        assert not removed
        return dict(seed=row['seed'],frames=0,active=False,early=False,recovered=0)
    assert all(run.lost(t-first) for t in removed)
    if mode!='clean':
        visible = {d['gate']['stamp'] for d in row['detections'] if run.lost(d['gate']['stamp']-first)}
        assert visible==(set() if mode=='stall' else removed)
    detections = iter(row['detections'])
    eye = sim.play.desk.Vision()
    last, seen = None,0
    for t in trace:
        now = t['obs']['now']
        for value in t['obs']['samples']:
            d = next(detections)
            stamp = d['gate']['stamp']
            if stamp in removed:
                assert not d[mode]
            wrist = d['wrist']
            hand = wrist['ball'] if wrist and now-wrist['stamp']<=.068 else None
            r = eye.observe(dict(stamp=stamp,face=d['face'],ball=d['ball']),hand)
            if value is None:
                assert not r
                continue
            assert d['ball'] and r and value==dict(t=stamp+.5,y=r['y'],z=r['z'],vz=r['vz'])
            if last is not None and stamp-last>.085 and now>=first:
                seen += 1
            last = stamp
        if t['started'] and not t['stopped']:
            assert last is not None and now-last<=.120000001
    assert next(detections,None) is None
    return dict(seed=row['seed'],frames=len(removed),active=True,
                stop=None if start is None else start-first,early=start is not None and start-first<.5,
                recovered=seen)


def verify(g):
    with patch.multiple(parent,run=run,ROLES=run.ROLES):
        return parent.verify(g)


def report(trial,check,files,refs,modes,inspect_row=inspect):
    summary = earlier.study.summarize
    def summarize(*args):
        with patch.object(earlier.study.panel.run,'LEVEL',trial.LEVEL):
            return summary(*args)
    files.update({Path(__file__),Path(parent.__file__),Path(trial.__file__),trial.ROOT/'PROTOCOL.md',
                  *[trial.path(g) for g in range(4)]})
    with patch.object(earlier.study,'summarize',summarize):
        earlier.report(trial,trial.ROLES,check,files,refs,'blend')
    dest = trial.ROOT/'results.json'
    d = json.loads(dest.read_text())
    rows = {}
    for name,s in d['statistics'].items():
        src = refs.get(name,trial)
        selected = [r for g in range(4) for r in sim.play.read(src.path(g)) if r['role']==name]
        rows[name] = selected
        s['tracking'] = [inspect_row(r,modes.get(name,'clean')) for r in selected]
        s['release'] = {label:base.count([r for r in d['groups'][name] if r['offer'] in js]) for label,js in
                        dict(first=[0],second=[1],changed=[2,3,4],back=[5,6,7],later=list(range(1,8))).items()}
        print(name,'early',sum(r['early'] for r in s['tracking']))
    for name in trial.ROLES:
        for k in refs:
            first = []
            for a,b in zip(rows[name],rows[k],strict=True):
                if a['offer']==0:
                    assert a['prefix']==b['prefix']
                    changed = False
                if changed:
                    continue
                for t,u in zip(a['trace'],b['trace'],strict=True):
                    if t['issued']!=u['issued']:
                        first.append(dict(seed=a['seed'],at=t['obs']['now']))
                        changed = True
                        break
            d['contrasts'][name][k]['first_change'] = first
    dest.write_text(json.dumps(d,allow_nan=False)+'\n')


def main():
    report(run,verify,set(),dict(online=run.previous),{k:k for k in run.ROLES})


if __name__=='__main__':
    main()
