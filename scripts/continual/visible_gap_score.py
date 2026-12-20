"""CL665. Audit age tags, exact prefix identity, and active reissue."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import middle_wrist_score as proof, visible_gap as job
from .visible_gap import ROOT,ROLES,warm,panel,worker,digest,center
from .interleaved_play import audit


def inspect(d,score,stride):
    r = d['record']
    # Check each delivered packet against its true mode before applying
    # the binary CL664 presence checks to the union of the two sources.
    for i,(x,*_) in enumerate(r['history']):
        if x is not None:
            assert i>=4 and not i%2 and x[6] in (0,1)
            mode = r['views'][(i-2)//2]
            assert mode==('outside' if x[6] else 'both')
    views = ['both' if k=='outside' else k for k in r['views']]
    return proof.inspect(dict(d,record=dict(r,views=views)),score,stride)


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(job.__file__),center.ROOT/'results.json',
             Path(audit.margin.__file__),Path(audit.clock.__file__),Path(proof.__file__)}
    baseline = worker._read(center.ROOT/'results.json')
    assert all(digest(k)==v for k,v in baseline['pins'].items())
    bank = warm.warm(files)
    result,cpu = {},0.
    for mode in ('normal','missing'):
        rows = []
        for i,ref in enumerate(baseline[mode]['rows']):
            path = panel.ROOT/mode/f'aligned-{i}.json.gz'
            old = center.ROOT/mode/f'carry-{i}.json.gz'
            files.update((path,old))
            aligned,_ = audit.check.audit.load(path)
            prev,_ = audit.check.audit.load(old)
            row = {}
            for role in ROLES:
                with patch.object(audit,'ROOT',ROOT/mode),patch.object(audit.job,'build',job.build),patch.object(
                        audit.check,'inspect',inspect):
                    _,v,d = audit.replay(i,role,bank,files)
                assert all(d[k]==prev[k]==aligned[k] for k in ('profile_sha256','case','release_index','twist',
                                                            'survey','condition','release','rig'))
                assert v['read']==ref['read'] and v['motion']==ref['motion']
                r = d['record']
                assert r['tape']['actions'][:16]==prev['record']['tape']['actions'][:16]
                assert [x[:6] if x else None for x,*_ in r['history'][:16]]==[
                    x for x,*_ in prev['record']['history'][:16]]
                if role==ROLES[0]:
                    main = d
                audit.check.audit.inputs(main,d)
                a,b = audit.readings(d),audit.readings(aligned)
                n = min(len(a),len(b))
                contact = min(v['first_contact_s'],ref['first_contact_s'])
                timing = audit.margin.timing(a[:n],b[:n],audit.source.job.clock(v['motion']),int(contact*1.e9))
                hit = [e['time'] for e in r['tape']['events'] if e['kind']=='contact']
                valid = len(hit)>=2 and (v['stop'] is None or v['stop']/60>hit[1])
                v.update(timing=timing,valid=valid,mono=r['views'].count('outside'))
                row[role] = v
                cpu += d['cpu']
            rows.append(row)
            print(mode,i,[(v['flights'],v['stop'],v['mono']) for v in row.values()],flush=True)
        result[mode] = dict(rows=rows)
        for role in ROLES:
            total = sum(r[role]['flights'] for r in rows)
            speed = all(r[role]['early']['early_stereo'] and r[role]['timing']['detected'] for r in rows)
            valid = all(r[role]['valid'] for r in rows)
            quality = total>=.8*sum(r['prior'] for r in baseline[mode]['rows']) and total>baseline[mode]['total']
            result[mode][role] = dict(total=total,speed=speed,valid=valid,quality=quality,passed=speed and valid and quality)
    passed = {k:all(v[k]['passed'] for v in result.values()) for k in ROLES}
    print(passed)
    worker._write(ROOT/'results.json',dict(**result,passed=passed,cpu=cpu+process_time()-begin,
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
