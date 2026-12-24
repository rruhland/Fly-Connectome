"""CL984. Reconstruct both outcomes before assigning any success labels."""
import json
from pathlib import Path
from statistics import mean
from time import process_time
from unittest.mock import patch

from . import failure_transfer as run, pivot_play_score as pivot
from .failure_transfer import ROOT,ROLES,job,sim,trial,PRIOR
from .pivot_play_score import audit,score

full = score.audit.full


def verify(g):
    model = json.loads(run.pivot.SOURCE.read_text())['model']
    validate,forward = audit.validate,score.audit.prior.verify

    def short(*args):
        with patch.object(sim.motor.long_offer,'LAST',59):
            return forward(*args)

    def check(row,x,k,old,slope,entries,cache):
        if k=='fixed' or (row['level'] is not None and row['offer']%2==0):
            entries.clear()
        return validate(row,x,k,old,slope,entries,cache)

    def rebuild(x,entries,k,old):
        return pivot.rebuild(x,entries,'first',old,model)

    with (patch.multiple(audit,run=run,ROLES=ROLES,rebuild=rebuild,validate=check),
          patch.object(score.audit.prior,'verify',short)):
        data,cpu = audit.verify(g)
    return data,cpu


def kind(r):
    if r['gate'] is None:
        return 'missed'
    if not any(r['active']):
        return 'zero'
    return 'success' if full.counts(r)['pair'] else 'short'


def compare(pairs):
    if not pairs:
        return dict(n=0)
    a,b = [[p[k] for p in pairs] for k in ROLES]
    def summary(rows):
        return dict(full.summary(rows),tilt=mean(abs(r['realized']) for r in rows))
    return dict(n=len(pairs),available=sum(r['stored'] for r in a),
                matched=sum(r['confidence']>=.5 for r in a),
                changed=sum(run.target(x['estimate'])!=run.target(y['estimate']) for x,y in zip(a,b,strict=True)),
                recall=summary(a),fixed=summary(b),effect=full.compare(a,b,full.strongest(a+b)))


def grade(groups,waits):
    pairs = []
    initial = groups['recall'][::2]
    for a,b,u,v in zip(initial,groups['fixed'][::2],groups['recall'][1::2],groups['fixed'][1::2],strict=True):
        assert a['seed']==b['seed']==u['seed']-1==v['seed']-1
        assert all(a[k]==b[k] for k in ('active','gate','drift','estimate','observed','contacts'))
        assert u['stored']==int(a['observed'] and a['drift'] is not None)
        assert not (a['stored'] or b['stored'] or v['stored'])
        pairs.append(dict(first=kind(a),recall=u,fixed=v))
    failed = [p for p in pairs if p['first']!='success']
    slices = dict(all=pairs,failed=failed)
    for name in ('missed','zero','short','success'):
        slices[name] = [p for p in pairs if p['first']==name]
    for name,level in [('weak',.74),('strong',.83)]:
        slices[name] = [p for p in pairs if p['recall']['level']==level]
        slices[name+'_failed'] = [p for p in failed if p['recall']['level']==level]
    parts = {name:compare(rows) for name,rows in slices.items()}
    diagnostic = {}
    for success in (False,True):
        rows = [p['recall' if (p['first']=='success')==success else 'fixed'] for p in pairs]
        diagnostic['success_only' if success else 'failure_only'] = full.summary(rows)
    windows = {m:{k:audit.paired.totals([p[k]['windows'][m] for p in pairs if 'windows' in p[k]])
                  for k in ROLES} for m in ('matched','full')}
    a,b = windows['matched'].values()
    assert a['seconds']==b['seconds']
    new = [p['recall']['seed'] for p in pairs if p['recall']['gate'] is None and p['fixed']['gate'] is not None]
    early = [r['seed'] for v in groups.values() for r in v if r['write'] is not None and r['write']<0]
    f = parts['failed']
    e = parts['all']['effect']
    checks = dict(coverage=f['n']>=8 and f['matched']>=4,
                  failures=bool(f['n'] and f['effect']['pair']['net']>=2 and f['effect']['triple']['net']>=0
                                and f['effect']['active']['drop_best']>0),
                  overall=e['pair']['net']>=0 and e['active']['drop_best']>0,
                  release=not early and not new and not any(r['allowed'] or r['wrote'] for v in waits.values() for r in v),
                  motion=a['turns']<=1.1*b['turns'] and a['jerk']<=1.1*b['jerk'])
    return dict(initial=full.summary(initial),parts=parts,diagnostic=diagnostic,windows=windows,
                new_misses=new,early=early,checks=checks,passed=all(checks.values()))


def main():
    start = process_time()
    prior = json.loads(run.pivot.SOURCE.read_text())
    assert all(score.base.digest(k)==v for k,v in prior['pins'].items())
    groups,waits,holds,cpu = score.base.collect(ROLES,verify,job.room.ROOMS)
    assert all(len(v)==48 for v in groups.values()) and all(len(v)==4 for v in waits.values())
    result = grade(groups,waits)
    files = {Path(__file__),ROOT/'PROTOCOL.md',run.pivot.SOURCE,run.learn.MODEL,PRIOR,job.pair.host.CAL,
             trial.prior.STATE,score.audit.PLANT,Path(f'scripts/continual/{job.SCRIPT}.cjs'),
             *[run.path(g) for g in range(4)],*[Path(m.__file__) for m in
             (run,pivot,run.pivot,audit,audit.check,audit.paired,run.learn,run.throw,trial,score,job,job.room,full)]}
    result.update(groups=groups,waits=waits,holds=holds,cpu=cpu+process_time()-start,
                  pins={str(p.resolve().relative_to(Path.cwd())):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['checks'],result['new_misses'],result['cpu'])
    for k,v in result['parts'].items():
        if v['n']:
            print(k,v['n'],v['matched'],v['changed'],[(v[r]['pair'],v[r]['triple'],v[r]['all_active']) for r in ROLES])


if __name__=='__main__':
    main()
