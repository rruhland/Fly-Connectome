"""CL677. Check motor checkpoints against identical public starts."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import game_transfer as job
from .game_transfer import FIXTURES,ROOT,ROLES,worker,digest,prior
from .motion_innovation_score import audit,proof


def compare(rows,k):
    delta = np.array([r[k]['flights']-r['practice']['flights'] for r in rows]).reshape(2,4)
    cameras = delta.sum(1)
    paired = delta.sum(0)
    schedule = np.array([paired[1]+paired[2],paired[0]+paired[3]])
    remove = int(paired.sum()-paired.max())
    early = all(r[k]['early']['early_stereo'] and r[k].get('timing',{}).get('detected') for r in rows)
    return dict(delta=delta.tolist(),cameras=cameras.tolist(),schedule=schedule.tolist(),without_best=remove,
        early=early,passed=bool(early and delta.sum()>=4 and min(cameras)>0 and min(schedule)>0 and remove>0))


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {Path(__file__),Path(job.__file__),ROOT/'PROTOCOL.md',Path(proof.__file__),Path(proof.proof.__file__)}
    banks = job.checkpoints(files)
    cpu = 0.
    rows = []
    for name,fixture in FIXTURES.items():
        src = fixture.ROOT/'results.json'
        files.add(src)
        previous = worker._read(src)
        assert all(digest(k)==v for k,v in previous['pins'].items())
        for i in range(4):
            paths = [fixture.ROOT/f'{k}-{i}.json.gz' for k in ('aligned','online')]
            files.update(paths)
            (aligned,_),(original,score) = map(audit.check.audit.load,paths)
            row = dict(camera=name,index=i,two=previous['rows'][i]['online'].copy())
            assert score[0]==row['two']['flights']
            for role in ROLES:
                def build(bank,view,k,make,*args):
                    assert k==role
                    return prior.build(bank,view,'online',make,*args)
                with patch.object(audit,'ROOT',ROOT/name),patch.object(audit.job,'build',build),patch.object(
                        audit.check,'inspect',proof.inspect):
                    _,v,d = audit.replay(i,role,banks[role],files)
                cpu += d['cpu']
                row[role] = v
                assert all(d[k]==original[k] for k in ('profile_sha256','rig','case','twist','release_index',
                                                       'release','condition','survey'))
                audit.check.audit.inputs(aligned,d)
                if v['before_contact']:
                    a,b = audit.readings(d),audit.readings(aligned)
                    n = min(len(a),len(b))
                    contact = min(v['first_contact_s'],previous['rows'][i]['aligned']['first_contact_s'])
                    v['timing'] = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(contact*1.e9))
                if role=='practice':
                    practice = d
                    audit.check.audit.inputs(practice,original)
                    row['two']['vs_practice'] = audit.grader.verify.contrast(original,practice)
                else:
                    audit.check.audit.inputs(practice,d)
                    v['vs_practice'] = audit.grader.verify.contrast(d,practice)
            rows.append(row)
    scores = {k:[r[k]['flights'] for r in rows] for k in ('practice','first','two','full')}
    results = {k:compare(rows,k) for k in ('first','two','full')}
    print(scores,results)
    worker._write(ROOT/'results.json',dict(rows=rows,scores=scores,results=results,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
