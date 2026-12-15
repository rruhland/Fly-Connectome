"""CL276. Reconstruct the motor and the trigger from public streams, then pair games."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import live_low as job,delivery_audit as delivery,live_low_replay
from .live_low import ROOT,GROUPS,ROLE,run,motor,low,digest,_read,_write


def verify(p,z,player,exemplar,F,bank):
    limits = player.limits
    act = np.array(p['actions'])
    records = []
    for k,w in enumerate(p['windows']):
        t = w['t']
        tick = {name:np.asarray(v) for name,v in w['ticks'][0].items()}
        np.testing.assert_allclose(z[t,9:19],np.r_[tick['q'][:5],tick['ref'][:5]],atol=1.e-10,rtol=0.)
        if not k:
            u = F.gesture(tick,limits,bank,1)
        else:
            prev = p['windows'][k-1]
            c = p['credit'][k-1]
            assert c['legal']
            log = prev['anticipation']
            assert [r[0] for r in log]==list(range(prev['outgoing'][0][0],t))
            assert [r[1] for r in log[-len(w['pre']):]]==[h['x'] for h in w['pre']]
            award = c['t']
            x = next((v for j,v,*_ in log if j==award),None)
            early = low.begin(k>=2,True,x) and x[3]<0
            first = next(v for j,v,*_ in log if j>award and v is not None and v[4]<-.85)
            cue = next(j for j,v,*_ in log if run.credit_cue.eligible('credit',v,j>award))
            lead = t-cue
            assert 1<=lead<=14
            use = early and low.accept(first)
            target = None
            for j,v,ref,flag in log:
                np.testing.assert_allclose(z[j,14:19],ref,atol=1.e-10,rtol=0.)
                assert flag==(j>=cue or (early and j>award))
                if flag and j<cue:
                    if target is None:
                        assert j==award+1
                        target = low.windup(np.array(ref),limits)
                    cmd = np.clip((target-ref)/limits[0,:5],-.8,.8)
                    np.testing.assert_allclose(act[j],np.r_[cmd,0.],atol=1.e-10,rtol=0.)
            h = w['pre'][-lead]
            np.testing.assert_allclose(z[cue,9:19],np.r_[h['q'][:5],h['ref'][:5]],atol=1.e-10,rtol=0.)
            if use:
                pre = low.prepare(exemplar,np.array(h['ref']),limits,lead)
                u,_ = low.motion(exemplar,tick['x'],tick['ref'],limits)
            else:
                tape,_,_ = player.choose(h['x'],h['q'],h['ref'])
                pre,u = tape[:lead],tape[lead:lead+32]
            np.testing.assert_allclose(act[cue:t],np.pad(pre,((0,0),(0,1))),atol=1.e-10,rtol=0.)
            if early:
                records.append(dict(launch=p['card']['id'],leg=k,tick=award+1,low=use,
                           won=p['credit'][k]['legal'],reply=k+1<len(p['windows'])))
        n = len(w['ticks'])
        expected = np.zeros((n,6))
        expected[:min(n,32),:5] = u[:n]
        np.testing.assert_allclose(act[t:t+n],expected,atol=1.e-10,rtol=0.)
    return records


def pair(a,b,moves):
    row = dict(before=a['returns'],after=b['returns'],delta=b['returns']-a['returns'],moves=moves)
    for p,q in zip(a['points'],b['points']):
        assert (p['card'],p['shot'])==(q['card'],q['shot'])
        t = next((j for j,(x,y) in enumerate(zip(p['actions'],q['actions'])) if x!=y),None)
        if t is None:
            assert p['actions']==q['actions'] and p['credit']==q['credit']
            continue
        first = moves[0]
        k = first['leg']
        assert first['launch']==p['card']['id'] and t==first['tick']==p['credit'][k-1]['t']+1
        assert p['credit'][:k]==q['credit'][:k]
        assert [v for v in p['events'] if v['step']<=t]==[v for v in q['events'] if v['step']<=t]
        won = [v['credit'][k]['legal'] for v in (p,q)]
        assert first['won']==won[1]
        return dict(row,saved=not won[0] and won[1],lost=won[0] and not won[1],change=t)
    assert not moves and len(a['points'])==len(b['points']) and row['delta']==0
    return dict(row,saved=False,lost=False,change=None)


def report():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    from scripts.experimental import tt1188_switch_witness as replay,tt462_streak_match as match
    files = {Path(__file__),job.PLAN,job.BANK,motor.BANK,F.BANK}
    files.update(Path(m.__file__) for m in (job,run,delivery,opt,F,replay,match,live_low_replay,run.trace.replay))
    with np.load(F.BANK) as z:
        bank = dict(z)
    rows,earned = [],[]
    cpu = 0.
    for panel,slot in GROUPS:
        folder = ROOT/f'panel-{panel}/case-{slot}/{ROLE}/direct'
        meta = motor.ROOT/f'panel-{panel}/results.json'
        files.add(meta)
        control = _read(meta)
        files.update(f for f in folder.parent.rglob('*') if f.is_file())
        plan,records,proof = map(_read,[folder/'protocol.json',folder/'fixed.json',folder.parent/'prepared.json'])
        assert records['protocol']==digest(folder/'protocol.json')
        assert all(digest(k)==v for k,v in plan['pins'].items())
        files.update(map(Path,plan['pins']))
        assert proof['source']==digest(folder/'fixed.json') and proof['data']==digest(folder.parent/'prepared.npz')
        assert proof['checker']==digest(Path(run.trace.replay.__file__)) and proof['replay']==digest(Path(replay.__file__))
        cpu += records['cpu']+proof['cpu']
        player = motor.Motor(False)
        with np.load(folder.parent/'prepared.npz') as z:
            for i,h in enumerate(records['files']):
                path = folder/f'fixed-{i:02}.json.gz'
                source = motor.ROOT/path.relative_to(ROOT)
                files.add(source)
                assert digest(path)==h and digest(source)==control['pins'][str(source)]
                g = _read(path)
                assert g['impulse']['grip']==digest(folder/f'grip-{i:02}.npz')
                assert g['protocol']==records['protocol'] and g['start']==g['end']==plan['start']
                assert match.verify_stream(g,plan['deck'],i)==records['stats']['scores'][i]
                moves = []
                for j,p in enumerate(g['points']):
                    moves += verify(p,z[f'{i}_{j}'],player,job.exemplar(panel),F,bank)
                earned += list(delivery.game(g,opt.flight))
                rows.append(dict(pair(_read(source),g,moves),panel=panel,slot=slot,game=i))
    assert len(rows)==16
    scores = [r['after'] for r in rows]
    rescued = [r['moves'][0] for r in rows if r['saved']]
    gain = sum(r['delta'] for r in rows)
    margin = gain-max(0,max(r['delta'] for r in rows))
    passed = (len({r['launch'] for r in rescued if r['launch'] in (15328,13069,3832,12658)})>=3
              and all(r['delta']>=0 for r in rows) and all(r['reply'] for r in rescued) and margin>0)
    return dict(rows=rows,gain=gain,margin=margin,passed=passed,cpu=cpu+process_time()-start,
                breadth=delivery.summary(earned,scores),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['gain'],r['margin'],r['passed'],r['cpu'])
    for row in r['rows']:
        if row['moves']:
            print(row)
