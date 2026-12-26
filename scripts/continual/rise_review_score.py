"""CL1213. Check timing of the first low against held-out camera histories."""
from dataclasses import replace
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time

import numpy as np

from . import rise_review as tool,image_interval_score as source
from .image_interval_score import model,lens,score

ROOT = Path('artifacts/cl1213_camera_phase')
SOURCES = {'1199_frame_play':['guided'],'1094_one_setup':['carry'],'1096_drifting_desk':['carry'],
           '1188_release_span':['higher','lower']}


def classify(r,mask=None,anchored=True):
    marks = lens.sim_marks(r['detections'])
    if not marks:
        return dict(seed=r['seed'],state='inactive')
    if mask:
        marks = obscure(marks,mask)
    row = dict(tool.inspect(marks,anchored),seed=r['seed'])
    if 'first' in row and len(r['contacts'])>=2:
        begin = next(d['gate']['read'] for d in r['detections'] if d['gate']['verified'])
        a,b = [1000*(c['time']-begin) for c in r['contacts'][:2]]
        row.update(physical=b+r['delay_ms']-row['first'],late=row['at']>=b,
                   skipped=row['first']-r['delay_ms']>(a+b)/2)
    return row


def grade(streams,w):
    rows = []
    for stream in streams:
        filtered = [r if r['state']=='in window' else dict(seed=r['seed']) for r in stream]
        for row,check in zip(model.replay(stream,w),model.replay(filtered,w),strict=True):
            if 'pred' in check:
                row['pred']['screened'] = check['pred']['offset']
                row['lessons'] = check['n']
            rows.append(row)
    comparable = [r for r in rows if r['state']=='in window']
    missed = [r for r in comparable if r.get('skipped')]
    false = [r for r in rows if r['state']!='in window' and r.get('skipped') is False]
    return dict(rows=rows,states={k:sum(r['state']==k for r in rows) for k in sorted({r['state'] for r in rows})},
                checked=sum('skipped' in r for r in rows),skipped=sum(r.get('skipped',False) for r in rows),
                late=sum(r.get('late',False) for r in rows),missed=[r['seed'] for r in missed],
                false=[r['seed'] for r in false],physical=score(comparable,'physical'),
                visible=score(comparable,'interval'))


MASKS = [(i,n) for i in (2,3,4) for n in (1,2,3)]


START = [(i,n) for i in (0,1) for n in (1,2,3)]


def obscure(marks,mask):
    i,n = mask
    return [replace(m,gap=None,dx=None) if i<=j<i+n else m for j,m in enumerate(marks)]


def drops(rows):
    checked = [r for r in rows if 'skipped' in r]
    accepted = [r for r in checked if r['state']=='in window']
    return dict(n=len(rows),inactive=sum(r['state']=='inactive' for r in rows),
                absent=sum(r['state']!='inactive' and 'first' not in r for r in rows),
                checked=len(checked),skipped=sum(r['skipped'] for r in checked),
                retained=len(accepted),missed=sum(r['skipped'] for r in accepted),
                false=sum(not r['skipped'] and r['state']!='in window' for r in checked),
                late=sum(r.get('late',False) for r in checked),
                still_late=sum(r.get('late',False) for r in accepted))


def main():
    start = process_time()
    ref = json.loads(tool.PRIOR.read_text())
    files = {Path(__file__),Path(tool.__file__),Path(source.__file__),tool.PRIOR,ROOT/'PROTOCOL.md',
             *map(Path,ref['pins'])}
    files.add(ROOT/'OCCLUSION.md')
    files.add(ROOT/'START.md')
    panels,masked = {},{}
    extra = {k:[] for k in (False,True)}
    for key,roles in SOURCES.items():
        for role in roles:
            streams,corrupt = [],{m:[] for m in MASKS}
            for g in range(4):
                path = ROOT.parent/f'cl{key}/part-{g}.json.gz'
                files.add(path)
                with gzip.open(path) as f:
                    raw = [r for r in json.load(f) if r['role']==role and r['level'] is not None]
                stream = [classify(r) for r in raw]
                assert stream==[classify(r,anchored=False) for r in raw]
                if role!='guided':
                    for m in MASKS:
                        corrupt[m].extend(classify(r,m) for r in raw)
                    for anchored in extra:
                        extra[anchored].extend(classify(r,m,anchored) for r in raw for m in START)
                assert len(stream)==8
                streams.append(stream)
            if role!='guided':
                masked[key[:4]+role] = {str(m):drops(v) for m,v in corrupt.items()}
            prior = np.array(ref['panels']['guided']['weights']) if role=='guided' else tool.weights()
            s = panels[key[:4]+role] = grade(streams,prior)
            print(key,role,s['states'],*[s[k] for k in ('checked','skipped','late','missed','false')])
            for target in ('physical','visible'):
                print(target,s[target]['n'],[round(s[target]['mae'][k],1) for k in ('frozen','offset','screened')])
    raw = subprocess.check_output(['git','show',lens.DESK],text=True)
    assert sha256(raw.encode()).hexdigest()==ref['inputs'][lens.DESK]
    desk = tool.review(StringIO(raw))
    for r,old in zip(desk,ref['panels']['desk']['rows'],strict=True):
        assert r['id']==old['seed']
        if r['state']=='in window':
            assert r['pred']['frozen']==old['pred']['frozen']
    print('desk',[(r['id'],r['state']) for r in desk])
    def obscured(anchored,masks,pre=False):
        corrupted = []
        for (_,marks),r in zip(tool.return_track.read(StringIO(raw)),desk,strict=True):
            for mask in masks:
                seq = marks if pre else [m for m in marks if m.read>=0]
                x = tool.inspect(obscure(seq,mask),anchored)
                if 'first' in x:
                    x['skipped'] = x['first']>r['first']+r['interval']/2
                    x['late'] = x['at']>=r['first']+r['interval']
                corrupted.append(x)
        return drops(corrupted)
    stress = {str(k):dict(sim=drops(v),desk=obscured(k,START),pre=obscured(k,MASKS,True)) for k,v in extra.items()}
    print(stress)
    vals = [v for s in masked.values() for v in s.values()]
    summary = dict(sim={k:sum(v[k] for v in vals) for k in vals[0]},desk=obscured(True,MASKS))
    print(summary)
    d = dict(panels=panels,desk=desk,masked=masked,summary=summary,stress=stress,cpu=process_time()-start,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
