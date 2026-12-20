"""CL646. Reconstruct both motor memories from public information."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_moments as job,survey_steering_score as prior
from .shared_moments import ROOT,ROLES,worker,digest,panel
from .survey_steering_score import check,grader,clock,source,readings,margin,difference

REFERENCE = panel.ROOT/'normal'


def replay(i,role,bank,files):
    from . import achieved_drop as base
    path = ROOT/f'{role}-{i}.json.gz'
    files.update((path,Path(__file__),Path(base.__file__),Path(base.response.__file__),
                  Path(grader.__file__),Path(grader.verify.__file__),Path(check.audit.__file__),
                  Path(grader.study.__file__),Path(job.__file__),source.split.DATA))
    d,s = check.audit.load(path)
    with np.load(source.split.DATA) as data:
        factor,_ = base.response.learn(data)
    players = []
    def capture(k,make,*args):
        step = job.build(bank,d['survey'],k,make,base,factor)
        players.append(step.__self__.player)
        return step
    v = grader.diagnostic(d,s,role,capture)
    p, = players
    assert p.rise is None and not p.bias.history
    assert (p.model.n>0)==(role!='frozen')
    if role=='frozen':
        np.testing.assert_array_equal(bank.prior[1],p.model.gram)
        np.testing.assert_array_equal(bank.prior[2],p.model.rhs)
    r = d['record']
    counts = np.array(r['tape']['actions'])[2::2,:5]*p.stride/(2*np.pi/4096)
    np.testing.assert_allclose(counts,np.rint(counts),atol=1.e-9)
    assert abs(counts).max()<=8+1.e-9
    v.update(early=clock.early(r,v['motion']),writes=p.model.n,
             coefficient_rms=prior.rms(bank.prior[0]-p.model.full()))
    return p.model,v,d


def summarize(rows):
    totals = {k:sum(r[k]['flights'] for r in rows) for k in rows[0]}
    contrasts = {k:difference(rows,'carry',k) for k in rows[0] if k!='carry'}
    for d in contrasts.values():
        d['rolls'] = d.pop('rigs')
    return dict(totals=totals,contrasts=contrasts,transfer=contrasts['cold']['benefit'],
        updating=all(contrasts[k]['benefit'] for k in ('rotated','frozen')),
        viable=contrasts['aligned']['gains']==4 and totals['carry']>=.8*totals['intact'])


def report():
    sys.setrecursionlimit(6000)
    begin = process_time()
    files = {ROOT/'PROTOCOL.md',REFERENCE/'results.json',Path(prior.__file__),Path(clock.__file__),
             Path(margin.__file__),Path(clock.first_stereo.__file__)}
    bank = job.prior_map(files)
    ref = worker._read(REFERENCE/'results.json')
    assert all(digest(k)==v for k,v in ref['pins'].items())
    rows,cpu = [],0.
    for i in range(4):
        refrow = ref['rows'][i]
        row = {k:refrow[k] for k in ('aligned','intact','survey','simple')}
        path = REFERENCE/f'aligned-{i}.json.gz'
        files.add(path)
        aligned,_ = check.audit.load(path)
        for role in ROLES:
            model,v,d = replay(i,role,bank,files)
            assert all(d[k]==aligned[k] for k in ('profile_sha256','twist','release','rig',
                    'condition','case','survey','release_index'))
            check.audit.inputs(aligned,d)
            if role=='carry':
                main = d
            check.audit.inputs(main,d)
            v['vs_carry'] = grader.verify.contrast(d,main)
            if v['before_contact']:
                a,b = readings(d),readings(aligned)
                n = min(len(a),len(b))
                contact = min(v['first_contact_s'],row['aligned']['first_contact_s'])
                v['timing'] = margin.timing(a[:n],b[:n],source.job.clock(v['motion']),int(contact*1.e9))
            row[role] = v
            cpu += d['cpu']
        rows.append(row)
        print(i,{k:v['flights'] for k,v in row.items()},flush=True)
    result = summarize(rows)
    print(result)
    worker._write(ROOT/'results.json',dict(rows=rows,**result,cpu=cpu+process_time()-begin,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    report()
