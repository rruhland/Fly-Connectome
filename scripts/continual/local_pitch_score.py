"""CL1389. Verify camera feedback, arm updates, pitch commands and motor outcomes."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import local_pitch as run, ready_return as portable, ready_feedback_score as export
from . import return_check_score as earlier
from .return_play_score import STEP
from .local_pitch import ROOT,MODES,player
from .return_check_score import study,verify,paired


def check(rows,g,policy):
    """Reconstruct the motor from public quantities and verify each receipt."""
    model = portable.Motor()
    profile = run.arm.Profile()
    for r in rows:
        assert r['seed'] not in player.policy()['training']
        assert r['local_center']==(player.MODE!='home')
        age = r['delay_ms'] if player.MODE in ('clock','home') else 40.
        assert abs(r['local_ms']-age)<1.e-9
        body = run.state(profile)
        np.testing.assert_allclose(body,r['local_body'],atol=1.e-10,rtol=0)
        origin = np.array(r['prefix']['origin'][1:4])/STEP
        offset = np.zeros(3) if r['local_center'] else origin
        u = v = np.zeros(3)
        revised = None
        for t in r['trace']:
            n,e,o = t['choice'],t['effect'],t['opening']
            assert bool(n)==bool(o and t['started'] and not t['stopped'])
            now = np.array(t['issued'][1:4])/STEP-origin
            if n:
                if revised is None and e['n']==1 and e['request'] and e['ratio'] is not None:
                    revised = e['request']['time'],e['ratio']
                speed = o['rise']/o['ratio']
                at,ratio = revised or (o['time']+2*speed*(.55-o['ratio'])/study.fit.fit.G,.55)
                h = 30*(at-t['obs']['now']-.5)
                np.testing.assert_allclose([h,ratio,*body],[n['h'],n['ratio'],*n['body']],atol=1.e-9,rtol=0)
                delta,blend = model.propose(h,ratio,speed,body,offset,u,v,.62)
                assert abs(n['blend']-blend)<1.e-9
                proposal = u+delta
                np.testing.assert_array_equal(proposal,np.clip(np.array(n['target'])/STEP+offset,-34,34)-offset)
                # Physical envelope stays tied to the untrimmed reference.
                np.testing.assert_array_equal(now,np.clip(origin+proposal,-34,34)-origin)
            else:
                np.testing.assert_array_equal(now,u)
            v,u = now-u,now
        data = export.convert(r)
        if data['active'] is not None:
            tape,_ = portable.arc.report.native(data)
            profile.follow(tape,learn=player.MODE!='frozen')


def audit(name):
    with run.setting(name),patch.multiple(study,ROOT=ROOT,check=check):
        study.audit(name)


def replay(rows,name):
    """Use only numeric Ready records. Measure enclosure by the outer joint limits."""
    session = portable.Replay(learn_body=name!='frozen')
    totals = dict(offers=0,active=0,expected=0,proposed=0,available=0,exact=0,bounded=0,trimmed=0)
    for r in rows[:8]:
        data = export.convert(r)
        session.prior = .62
        session.delay = r['local_ms']*.001
        if not r['local_center']:
            data['home'] = [0.]*5
        out = session.drop(data)
        totals['offers'] += 1
        if data['active'] is None:
            continue
        totals['active'] += 1
        np.testing.assert_allclose(out['body'],r['local_body'],atol=1.e-10,rtol=0)
        first = next(t['obs']['now'] for t in r['trace'] if t['started'])
        actions = {}
        old = np.array(r['prefix']['origin'][1:4])/STEP
        for t in r['trace']:
            elapsed = t['obs']['now']-first
            if t['choice'] and elapsed<.6-1.e-8:
                actions[round(1000*elapsed,4)] = old
            old = np.array(t['issued'][1:4])/STEP
        totals['expected'] += len(actions)
        for x in out['proposals']:
            totals['proposed'] += 1
            before = actions.get(round(x['ms'],4))
            if before is None:
                continue
            totals['available'] += 1
            after = np.clip(before+x['delta'],-34,34)
            totals['exact'] += int(x['delta']==x['issued'])
            totals['bounded'] += int(np.array_equal(after-before,x['issued']))
            totals['trimmed'] += int(not np.array_equal(after-before,x['delta']))
    return totals


def powered(r):
    count = 0
    for success in r['active'][1:]:
        if not success:
            break
        count += 1
    return count


def score(folder,roster,names):
    files = {Path(__file__),Path(run.__file__),Path(run.__file__).with_suffix('.cjs'),
             folder/'PROTOCOL.md',roster.ROOT/'results.json',portable.ROOT.parent/'cl1387_ready_return/results.json'}
    for p in list(files):
        if p.name=='results.json':
            prior = json.loads(p.read_text())
            for k,h in prior['pins'].items():
                if Path(k) not in files:
                    assert sha256(Path(k).read_bytes()).hexdigest()==h,k
                files.add(Path(k))
    groups,waits,traces,checks = {},{},{},{}
    cpu = 0.
    started = process_time()
    for name,path in names.items():
        a = json.loads((path/'audit.json').read_text())
        files.add(path/'audit.json')
        for k,h in a['pins'].items():
            assert sha256(Path(k).read_bytes()).hexdigest()==h,k
            files.add(Path(k))
        groups[name] = [dict(r,role=name) for r in a['records']]
        waits[name] = a['waits']
        if path.parent==folder:
            cpu += a['cpu']
        for g in range(4):
            raw = verify.sim.play.read(path/f'part-{g}.json.gz')
            traces.update({(name,r['seed']):r for r in raw})
            if path.parent==folder:
                c = replay(raw,name)
                checks[name] = {k:v+checks.get(name,{}).get(k,0) for k,v in c.items()}
    for g in range(4):
        seed = roster.FIRST+9*g
        a = traces['local',seed]
        assert a==traces['frozen',seed]
        for k in names:
            b = traces[k,seed]
            assert all(a[f]==b[f] for f in ('prefix','warm','idle','cue','x'))
            for x,y in zip(a['trace'],b['trace'],strict=True):
                assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                if x['issued']!=y['issued']:
                    break
    core = verify.report.earlier
    with patch.object(core.study.panel.run,'LEVEL',roster.LEVEL):
        stats = core.study.panel.summarize(groups,waits,traces)
    tails = {}
    for name,s in stats.items():
        rows = groups[name]
        s['rooms'] = [verify.results.base.count([r for r in rows if r['group']==g]) for g in range(4)]
        s['phases'] = {k:verify.results.base.count([r for r in rows if r['offer'] in ids]) for k,ids in
                       dict(first=[0],second=[1],turn=[2,5],later=[1,3,4,6,7],restored=[6,7]).items()}
        s['weak'] = verify.results.base.count([r for r in rows if r['level']==min(roster.LEVEL)])
        s['runs'] = {r['seed']:powered(r) for r in rows}
        assert sum(s['runs'].values())==s['all']['all_active']
        tails[name] = {r['seed']:earlier.movement(traces[name,r['seed']]) for r in rows}
        print(name,s['all'],s['sustained'],checks.get(name))
    matched = [seed for seed in tails['local'] if all(z[seed] and 'measured_path' in z[seed] for z in tails.values())]
    tail = dict(seeds=matched,rows=tails,median={k:float(np.median([a[j]['measured_path'] for j in matched]))
                                                for k,a in tails.items()})
    contrasts = {}
    for name in names:
        if name=='local':
            continue
        result = core.study.prior.audit.matched.contrast('local',name,groups,traces,waits)
        runs,other = (stats[k]['runs'] for k in ('local',name))
        result['gain'] = [j for j in runs if runs[j]>other[j]]
        result['loss'] = [j for j in runs if runs[j]<other[j]]
        pair = {k:[] for k in ('local',name)}
        for seed in runs:
            blocks = {k:paired.extract(traces[k,seed]) for k in pair}
            n = min(map(len,blocks.values()))
            if n:
                for k,b in blocks.items():
                    pair[k].append(paired.measure(b[:n],'issued'))
        result['issued'] = {k:paired.totals(v) for k,v in pair.items()}
        contrasts[name] = result
        print(name,result['gain'],result['loss'])
    return dict(groups=groups,waits=waits,statistics=stats,contrasts=contrasts,tail=tail,replay=checks,
                cpu=cpu+process_time()-started,
                pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})


def main():
    names = {k:ROOT/k for k in MODES}
    names.update(prepared=run.panel.ROOT/'neutral',previous=run.panel.ROOT/'original/neutral')
    result = score(ROOT,run.panel,names)
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
