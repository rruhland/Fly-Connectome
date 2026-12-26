"""CL1399. Verify camera feedback, arm updates, pitch commands and motor outcomes."""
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
from .local_pitch import player
from . import next_pitch as pitch, next_flight as flight, pitch_stream_score as records
from .next_flight import ROOT, GROUPS, fresh
from .return_check_score import study,verify,paired


def check(rows,g,policy):
    """Reconstruct the motor from public quantities and verify each receipt."""
    training = json.loads(pitch.WEIGHTS.read_text())["training"]
    profile = run.arm.Profile()
    for r in rows:
        model = pitch.Motor()
        assert r['seed'] not in training and r['seed'] not in player.policy()['training']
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
                model.revised = revised is not None
                delta,blend = model.propose(h,ratio,speed,body,offset,u,v,.62)
                assert (model.period is None)==(n['period'] is None)
                np.testing.assert_allclose([h,h+(model.period or 0),ratio,*body,blend],
                                           [n['originalH'],n['h'],n['ratio'],*n['body'],n['blend']],atol=1.e-9,rtol=0)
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


def audit(group):
    with flight.setting(group,'local'),patch.multiple(study,ROOT=ROOT/group,check=check):
        study.audit('local')


def runs(row,mm):
    n = 0
    for speed,height,*_ in row['contacts'][1:]:
        if speed<=50 or height<mm:
            break
        n += 1
    return n


def describe(data,traces):
    rows = data['records']
    assert len(rows)==32 and len(data['waits'])==4
    scores = {r['seed']:runs(r,45) for r in rows}
    for row in rows:
        count = 0
        for hit in row['active'][1:]:
            if not hit:
                break
            count += 1
        assert scores[row['seed']]==count
    def hits(js):
        return sum(scores[r['seed']] for r in rows if r['offer'] in js)
    n = np.array(list(scores.values()))
    return dict(hits=int(n.sum()),median=float(np.median(n)),reached=[int(sum(n>=i)) for i in (1,2,3,8)],
                runs=scores,first=hits([0]),switch=hits([2,5]),other=hits([1,3,4,6,7]),
                thresholds=[sum(runs(r,mm) for r in rows) for mm in range(35,56,5)],
                missed=[r['seed'] for r in rows if r['gate'] is None],
                waits=sum(bool(r['wrote']) for r in data['waits']),
                rise=[sum(r['contacts'][i][1] for r in rows if len(r['contacts'])>i)/32 for i in (1,2,3)],
                tails={seed:earlier.movement(traces[seed]) for seed in scores})


def compare(group,files):
    old = run.ROOT if group=='repeat' else fresh.ROOT
    stats,traces = {},{}
    checks = []
    for name,path in [('new',ROOT/group/'local'),('old',old/'local')]:
        src = path/'audit.json'
        data = json.loads(src.read_text())
        files.add(src)
        for k,h in data['pins'].items():
            assert sha256(Path(k).read_bytes()).hexdigest()==h,k
            files.add(Path(k))
        traces[name] = {}
        if name=='new':
            cpu = data['cpu']
        for g in range(4):
            rows = verify.sim.play.read(path/f'part-{g}.json.gz')
            traces[name].update({r['seed']:dict(r,g=g) for r in rows[:8]})
            if name=='new':
                session = pitch.stream.Session()
                with patch.object(pitch.stream,'Attempt',pitch.Attempt):
                    for r in rows:
                        out = session.replay(export.convert(r))
                        checks.append(records.compare(r,out))
        stats[name] = describe(data,traces[name])
    a,b = stats['new'],stats['old']
    for seed,r in traces['new'].items():
        prior = traces['old'][seed]
        assert r['offer']==prior['offer'] and r['level']==prior['level']
        if r['offer']==0:
            assert all(r[f]==prior[f] for f in ('prefix','warm','idle','cue','x'))
            for x,y in zip(r['trace'],prior['trace'],strict=True):
                assert x['obs']==y['obs'] and x['encoder']==y['encoder']
                if x['issued']!=y['issued']:
                    assert x['choice'] and x['choice']['period'] is not None
                    break
    idx = [j for j in a['runs'] if all(v['tails'][j] and 'measured_path' in v['tails'][j] for v in stats.values())]
    for val in stats.values():
        q = [val['tails'][j]['measured_path'] for j in idx]
        val['tail'] = [float(np.median(q)),max(q)]
    motion = paired.summarize(paired.panel(traces['new'],traces['old'])['data'])
    gains = [i for i,n in a['runs'].items() if n>b['runs'][i]]
    losses = [i for i,n in a['runs'].items() if n<b['runs'][i]]
    totals = {k:sum(r[k] for r in checks) for k in checks[0] if k not in ('seed','difference')}
    print(group,gains,losses,totals)
    return dict(stats=stats,matched=idx,motion=motion,gains=gains,losses=losses,
                checks=checks,totals=totals,cpu=cpu)


def main():
    t = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(pitch.__file__),Path(flight.__file__),
             Path(flight.__file__).with_suffix('.cjs'),Path(records.__file__),Path(pitch.stream.__file__)}
    for src in (ROOT.parent/'cl1398_gradual_drive/results.json',records.ROOT/'results.json'):
        files.update([src,*map(Path,json.loads(src.read_text())['pins'])])
    panels = {k:compare(k,files) for k in GROUPS}
    d = dict(panels=panels,cpu=sum(v['cpu'] for v in panels.values())+process_time()-t,
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    else:
        main()
