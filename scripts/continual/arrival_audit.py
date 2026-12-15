"""CL225. Reconstruct actions and observer writes from the public point records."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import arrival_games as run, pan_games_score as base, delivery_audit as delivery
from .arrival_games import ROOT,Deck,job,_read,_write,digest,motor


class Witness:
    def __init__(self,panel,role):
        self.panel,self.role = panel,role
        self.brain = motor.Motor(role=='online')
        with np.load(run.baseline.BANK) as bank:
            self.practiced = set(bank['launch'])
        self.rows = []
        self.slot = self.game = -1

    def checkpoint(self):
        state = self.brain.observer
        root = run.folder(self.panel,self.slot,self.role)
        with np.load(root/'observer.npz') as f:
            assert self.before==int(f['before']) and state.n==int(f['n'])
            np.testing.assert_array_equal(state.coef,f['coef'])
            np.testing.assert_array_equal(state.cov,f['cov'])

    def start(self):
        if self.slot>=0:
            self.checkpoint()
        self.slot += 1
        self.counter = 0
        self.before = self.brain.observer.n


def audit(point,z,witness,role,F,bank,limits):
    """Replay the full observation sequence, including missing packets and odd ticks."""
    actuated,history = np.array(point['actions']),point['windows']
    choices,leads = [],[]
    mask = []
    m = witness.brain
    if point['point_index']==0:
        witness.game += 1
        if witness.game%4==0:
            witness.start()
    for k,(w,c,delivery) in enumerate(zip(history,point['credit'],point['placements']['delivered'],strict=True)):
        t = w['t']
        x = w['ticks'][0]
        tick = {name:np.array(v) for name,v in x.items()}
        np.testing.assert_allclose(z[t,9:19],np.r_[tick['q'][:5],tick['ref'][:5]],rtol=0.,atol=1.e-10)
        n = len(w['ticks'])
        cue = None
        if k:
            prev = history[k-1]
            credit = point['credit'][k-1]
            assert credit['legal']
            log = prev['anticipation']
            assert [v[0] for v in log]==list(range(prev['outgoing'][0][0],t))
            assert [v[1] for v in log[-len(w['pre']):]]==[v['x'] for v in w['pre']]
            cue = next((h for h,a,ref,_ in log if h>credit['t'] and a is not None and a[4]<-.85 and a[1]<=.15),None)
            for h,a,ref,flag in log:
                assert flag==(cue is not None and h>=cue)
                np.testing.assert_allclose(ref,z[h,14:19],rtol=0.,atol=1.e-10)
        code = 0
        lead = t-cue if cue is not None else 0
        source = label = forecast = None
        prior = m.observer.n
        if cue is not None:
            assert 1<=lead<=14 and cue>60*delivery['far_contact']['time']
            pre = w['pre'][-lead:]
            h = pre[0]
            np.testing.assert_allclose(z[cue,9:19],np.r_[h['q'][:5],h['ref'][:5]],rtol=0.,atol=1.e-10)
            u,source,f = m.choose(h['x'],h['q'],h['ref'])
            forecast = f.tolist()
            witness.counter += 1
            code = witness.counter
            packets = [r['x'] for r in pre+w['ticks']]
            pair = motor.cam.measurement(packets)
            if pair is not None:
                delay,target = pair
                label = cue+delay
                contact = delivery.get('near_contact')
                assert not contact or label < 60*contact['time']+1.e-8
                if m.online:
                    m.observer.observe(*motor.cam.features(packets[0]),target)
            m.pending = None
        else:
            u = F.gesture(tick,limits,bank,1)
        expected = np.zeros((lead+n,6))
        active = lead+min(n,32)
        expected[:active,:5] = u[:active]
        np.testing.assert_allclose(actuated[t-lead:t+n],expected,rtol=0.,atol=1.e-10)
        if k:
            leads.append(lead)
            line = delivery.get('receive_line')
            witness.rows.append(dict(game=witness.game,point=point['point_index'],leg=k,launch=point['card']['id'],
                source=source,cue=cue,label=label,lead=lead,forecast=forecast,prior=prior,paid=c['legal'],
                hit=bool(delivery.get('near_contact')),height=line['xyz'][2] if line else None))
        choices.append(code)
        mask.append(lead+n)
    if history:
        assert not any(row[3] for row in history[-1].get('anticipation',[]))
    else:
        assert point['reason']=='no_playable_feed'
    return choices,sum(mask),leads


def summary(rows):
    cues = [r['cue'] for r in rows if r['cue'] is not None]
    labels = [r['label'] for r in rows if r['label'] is not None]
    return dict(earned=len(rows),legal=sum(r['paid'] for r in rows),hits=sum(r['hit'] for r in rows),
                fallback=len(rows)-len(cues),labels=len(labels),odd_cue=sum(t%2 for t in cues),
                odd_label=sum(t%2 for t in labels),after_win=sum(r['label'] is not None and r['paid'] for r in rows))


def verify(panel,role,files):
    from scripts.experimental import tt2054_live_policy as F
    limit = base.old.base.deck.live_wing.w.m.cap.DATA
    files.update([F.BANK,limit])
    tracker = Witness(panel,role)
    for slot in range(4):
        files.add(run.folder(panel,slot,role)/'observer.npz')
    with np.load(F.BANK) as f,np.load(limit) as l:
        bank,limits = dict(f),l['limits']
    with run.context(panel,role),patch.object(base.pilot,'audit',audit):
        games,checks = base.pilot.group(role,files,tracker,F,bank,limits)
    tracker.checkpoint()
    assert tracker.game==15 and tracker.slot==3
    checks.pop('high')
    checks.update(summary(tracker.rows),records=tracker.rows)
    return games,checks


def compare(a,b):
    rows = [base.previous.difference(g,h) for g,h in zip(a,b,strict=True)]
    changes = [r for r in rows if r['change'] is not None]
    assert all(not r['premature'] for r in changes)
    delta = [r['delta'] for r in rows]
    return dict(changed=len(changes),saved=sum(r['net']>0 for r in changes),
                displaced=sum(r['net']<0 for r in changes),gained=sum(v>0 for v in delta),
                lost=sum(v<0 for v in delta),net=sum(delta),margin=sum(delta)-max([0]+delta),rows=rows)


def report(panel):
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1730_approach_history as opt,tt1188_switch_witness as replay
    stock = Deck(panel).root
    meta = stock/'results.json'
    files = {meta,Path(__file__),run.PLAN,Deck(panel).DECK,motor.BANK,run.baseline.BANK,Path(delivery.__file__)}
    files.update(Path(x.__file__) for x in (run,motor,motor.path,motor.cam,job,base,base.pilot,base.previous,
                                             base.old.audit,run.trace.replay,replay,opt))
    verified = _read(meta)
    assert all(digest(k)==v for k,v in verified['pins'].items())
    originals = sorted(stock.glob('case-*/stock/direct/fixed-*.json.gz'))
    assert len(originals)==16 and all(verified['pins'][str(f)]==digest(f) for f in originals)
    files.update(originals)
    games = {'stock':[_read(f) for f in originals]}
    checks = {}
    for role in run.ROLES:
        games[role],checks[role] = verify(panel,role,files)
    results = {k:base.old.audit.summarize(g) for k,g in games.items()}
    assert results['stock']['scores']==verified['panels']['stock']['scores']
    breadth = {k:base.breadth(g,opt.flight) for k,g in games.items()}
    for k,v in results.items():
        records = [r for g in games[k] for r in delivery.game(g,opt.flight)]
        breadth[k]['verified'] = delivery.summary(records,v['scores'])
        assert v['replies'][0]==breadth[k]['n']==len(records)
        v['first5'] = sum(v['scores'][:5])
        if k!='stock':
            assert checks[k]['earned']==v['replies'][0]
    diff = {a+'_'+b:compare(games[a],games[b]) for a,b in
            (('stock','frozen'),('stock','online'),('frozen','online'))}
    stock,online = results['stock'],results['online']
    advance = (diff['stock_online']['margin']>0 and online['zeros']<=stock['zeros'] and online['median']>=stock['median'])
    repeat = max(results[k]['total'] for k in run.ROLES)>=.75*stock['total']
    return dict(players=results,checks=checks,breadth=breadth,diff=diff,advance=advance,repeat=repeat,
            online_gain=diff['frozen_online']['margin']>0,
            cpu=sum(r['cpu']+r['replay'] for r in checks.values())+process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    panel = int(sys.argv[1])
    out = report(panel)
    _write(ROOT/f'panel-{panel}/results.json',out)
    print('repeat',out['repeat'],'advance',out['advance'],'online',out['online_gain'],out['cpu'])
    for role,v in out['players'].items():
        print(role,v['scores'],v['total'],v['median'],v['zeros'],v['replies'])
    for k,v in out['diff'].items():
        print(k,{h:z for h,z in v.items() if h!='rows'})
