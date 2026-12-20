"""CL691. Check predicted first changes in native play and isolate carryover."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import donor_precision as job,held_transfer_score as previous
from .donor_precision import ROOT,ARCHIVE,ROLES,SOURCES,old,digest,worker
from .held_transfer_score import audit,proof,base,compare


def contrasts(scores):
    results = {}
    for k in ROLES:
        src,arm = k.split('_')
        against = ['practice','aligned','novice','frozen',*(src+'_'+s for s in old.KINDS)]
        if arm=='precision':
            against.append(src+'_scale')
        results[k] = {m:compare(scores,k,m) for m in against}
    passes = {}
    for arm in ('motor','precision','scale'):
        passes[arm] = all(results[src+'_'+arm][k]['passed'] for src in SOURCES
                       for k in (['practice',src+'_scale'] if arm=='precision' else ['practice']))
    return results,passes


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(__file__),Path(previous.__file__),Path(proof.__file__),Path(proof.proof.__file__),
             Path(audit.margin.__file__),Path(audit.clock.__file__),Path(base.__file__),Path(base.response.__file__),
             ROOT/'prefix.json',ARCHIVE/'results.json'}
    prefix = worker._read(ROOT/'prefix.json')
    controls = worker._read(ARCHIVE/'results.json')
    assert all(digest(p)==v for r in (prefix,controls) for p,v in r['pins'].items())
    banks,selection = job.checkpoints(files)
    assert selection==controls['selection']
    rows,cpu = [],0.
    for i in range(4):
        row = {}
        for k in ROLES:
            def build(bank,view,role,*args):
                return old.prior.build(bank,view,'online',*args)
            with patch.object(audit,'ROOT',ROOT),patch.object(audit.job,'build',build),patch.object(
                    audit.check,'inspect',proof.inspect):
                _,v,d = audit.replay(i,k,banks[k],files)
            assert (str(old.right.SCREEN) in d['pins'])==bool(i%2)
            src,kind = k.split('_')
            role = src+'_pooled' if kind=='motor' else 'practice'
            path = ARCHIVE/f'{role}-{i}.json.gz'
            files.add(path)
            ref,_ = audit.check.audit.load(path)
            assert all(ref[f]==d[f] for f in ('rig','release','survey','profile_sha256','twist',
                                             'condition','case','release_index'))
            audit.check.audit.inputs(ref,d)
            first = audit.grader.verify.contrast(d,ref)
            forecast = prefix['results'][src+'_pooled_'+kind]['rows'][i]
            assert first['action']==forecast['first']
            v.update(vs_same_motor=first)
            c = controls['rows'][i][role]
            if first['action'] is None or first['action']/60>=forecast['contact']:
                assert c['first_contact_s']==v['first_contact_s']
            row[k] = v
            cpu += d['cpu']
        rows.append(row)
    scores = dict(controls['scores'],**{k:[r[k]['flights'] for r in rows] for k in ROLES})
    results,passes = contrasts(scores)
    print({k:(sum(v),v) for k,v in scores.items()},passes)
    worker._write(ROOT/'results.json',dict(rows=rows,scores=scores,contrasts=results,passes=passes,
        cpu=cpu+process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
