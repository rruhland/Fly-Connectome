"""CL601. Check optical changes against identical releases and joint memory."""
from pathlib import Path
from time import process_time
import json
from . import view_swap as trial
from .view_swap import ROOT,prior
from .roll_memory_score import grader,check


def report():
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',prior.ROOT/'results.json'}
    files.update(Path(m.__file__) for m in (trial,prior,prior.job,prior.job.job,prior.job.experiment,
                 prior.views,prior.runner,prior.learned,prior.prior,grader,grader.verify,check,check.audit))
    rows = []
    cpu = 0.
    for block in range(2):
        for i in range(4):
            records = []
            row = dict(block=block,slot=i)
            for root,key in ((prior.ROOT,'original'),(ROOT,'swap')):
                path = root/str(block)/f'half-{i}.json.gz'
                files.add(path)
                d,s = check.audit.load(path)
                assert d['role']=='half'
                def capture(k,make,*args):
                    return prior.job.transform(d['survey'],k,make,*args)
                v = grader.diagnostic(d,s,'half',capture)
                v.update(lead_ms=None if v['motion'] is None else
                         1000*(v['first_contact_s']-v['motion']/60))
                r = d['record']
                # At write t, the exposure at t-4 was reconstructed at t-2.
                if v['motion'] is not None:
                    t = v['motion']
                    v['early_views'] = r['views'][1:t//2]
                    v['initial_y_speed'] = r['history'][t][0][4] if r['history'][t][0] else None
                    v['initial_rates'] = r['tape']['actions'][t][:5]
                row[key] = v
                records.append(d)
            ref,d = records
            cpu += d['cpu']
            assert all(ref[k]==d[k] for k in ('profile_sha256','release','condition','case','rig','twist'))
            assert ref['survey']['q']==d['survey']['q']
            assert ref['record']['capture_sha256']!=d['record']['capture_sha256']
            row.update(grader.verify.contrast(d,ref))
            rows.append(row)
            print(block,i,row['original']['flights'],v['flights'],v['lead_ms'],row['action'],flush=True)
    recovered = sum(r['swap']['flights']>=3 for r in rows if r['slot']>=2)
    reversed_count = sum(r['swap']['flights']==1 and r['original']['flights']>1 for r in rows if r['slot']<2)
    result = dict(rows=rows,recovered=recovered,reversed=reversed_count,passed=min(recovered,reversed_count)>=3,
                  cpu=cpu+process_time()-start,
                  pins={str(f.resolve().relative_to(Path.cwd())):prior.prior.study.snapshot.digest(f) for f in files})
    print(recovered,reversed_count,result['passed'],result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    report()
