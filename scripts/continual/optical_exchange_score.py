"""CL662. Check observations, reconstruct joint commands, and compare flights."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import optical_exchange as job, early_pair_score as paired
from .optical_exchange import ROOT,ROLES,worker,digest,panel,warm
from .interleaved_play import audit


def summary(rows):
    totals = {k:sum(r[k]['flights'] for r in rows) for k in rows[0]}
    early = {k:sum(bool(r[k]['before_contact']) for r in rows) for k in ROLES}
    changes = {k:[r['learned']['flights']-r[k]['flights'] for r in rows] for k in totals if k!='learned'}
    ok = (totals['learned']>=.8*totals['ballistic'] and
          totals['learned']>max(totals['aligned'],totals['constant']))
    return dict(totals=totals,before=early,differences=changes,passed=ok)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {ROOT/'PROTOCOL.md',job.DATA,Path(job.__file__),Path(__file__),Path(paired.__file__),
             Path(audit.margin.__file__),Path(audit.clock.__file__)}
    bank = warm.warm(files)
    results,cpu = {},0.
    for mode in ('normal','missing'):
        folder = ROOT/mode
        ref = panel.ROOT/mode
        files.add(ref/'results.json')
        data = worker._read(ref/'results.json')
        assert all(digest(k)==v for k,v in data['pins'].items())
        rows = []
        for i,base in enumerate(data['rows']):
            row = {'aligned':base['aligned']}
            path = ref/f'aligned-{i}.json.gz'
            files.add(path)
            aligned,_ = audit.check.audit.load(path)
            for role in ROLES:
                with patch.object(audit,'ROOT',folder),patch.object(audit.job,'build',job.build):
                    state,v,d = audit.replay(i,role,bank,files)
                assert all(d[k]==aligned[k] for k in ('profile_sha256','twist','release','rig',
                    'condition','case','survey','release_index'))
                audit.check.audit.inputs(aligned,d)
                assert all(x['change_mm'] in (None,0.) for x in d['range_trace'])
                if mode=='missing':
                    paired.matched(worker._read(ROOT/'normal'/f'{role}-{i}.json.gz'),d)
                elif role=='ballistic':
                    old = warm.ROOT/f'carry-{i}.json.gz'
                    files.add(old)
                    assert d['record']['tape']['actions']==worker._read(old)['record']['tape']['actions']
                if v['before_contact']:
                    a,b = audit.readings(d),audit.readings(aligned)
                    n = min(len(a),len(b))
                    contact = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                    v['timing'] = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(contact*1.e9))
                row[role] = v
                cpu += d['cpu']
            rows.append(row)
            print(mode,i,[(v['flights'],v['before_contact']) for v in row.values()],flush=True)
        results[mode] = dict(rows=rows,**summary(rows))
        print(summary(rows))
    passed = all(r['passed'] for r in results.values()) and results['normal']['before']['learned']==4
    print('passed',passed)
    worker._write(ROOT/'results.json',dict(**results,passed=passed,cpu=cpu+process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
