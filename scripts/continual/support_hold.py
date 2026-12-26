"""CL1458. Offline physics after the last ordinary table-supported command."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from . import desk_window as desk
from .support_prefix import ROOT, SOURCE, PANELS, cpu

STEP = 360/4096


def camera(now, stamp, good, wrist):
    age = None if good is None else now-good
    return dict(ok=desk.table(now,stamp),gap_ms=age,
                brief=age is not None and 0<=age<170,
                wrist=wrist is not None and 0<=now-wrist<68)


def native(trace):
    """Support is evaluated before any proposed action on this read."""
    stamp = good = wrist = None
    rows = []
    for t in trace:
        obs = t['obs']
        now = obs['now']*1000
        for point,(s,_),hand in zip(obs['samples'],obs['frames'],obs['hand'],strict=True):
            assert s*1000<=now+1e-6
            stamp = s*1000 if point else None
            if point:
                good = stamp
            if hand and hand['ball']:
                assert hand['stamp']*1000<=now+1e-6
                wrist = hand['stamp']*1000
        if t['started'] and not t['stopped']:
            rows.append(camera(now,stamp,good,wrist))
    return rows


def windows(pins):
    """Preserve the CL1443 pressure schedules and recover last good frame age."""
    logs,_ = desk.hardware(pins)
    source = desk.DESK+':artifacts/real_bouncing/desk65/optical.csv'
    raw = subprocess.check_output(['git','show',source])
    assert sha256(raw).hexdigest()==pins[source]
    frames = list(csv.DictReader(raw.decode().splitlines()))
    result = {}
    for name,reads in logs.items():
        marks = [r for r in frames if r['id']==name]
        stamp = good = None
        i = 0
        out = []
        for r in reads:
            while i<len(marks) and float(marks[i]['read_ms'])<=r['at']:
                m = marks[i]
                stamp = float(m['frame_ms']) if int(m['point']) else None
                if stamp is not None:
                    good = stamp
                i += 1
            q = camera(r['at'],stamp,good,None)
            assert q['ok']==r['ok']
            out.append(q)
        result[name] = out
    return result


def plan(rows, recorded=None, require_table=True):
    """Number of original active writes retained. Never infer fallback permission."""
    n = len(rows) if recorded is None else min(len(rows),len(recorded))
    support = []
    for i in range(n):
        failed = [rows[i]] if not rows[i]['ok'] else []
        if require_table and recorded is not None and not recorded[i]['ok']:
            failed.append(recorded[i])
        support.append((not failed,all(f['brief'] for f in failed),rows[i]['wrist']))
    cut = next((i for i,(ok,_,_) in enumerate(support) if not ok),n)
    reason = 'expiry'
    if cut<n:
        reason = 'native' if not rows[cut]['ok'] else 'desk'
        if reason=='native' and require_table and recorded is not None and not recorded[cut]['ok']:
            reason = 'both'
    elif n<len(rows):
        reason = 'terminal'
    return dict(cut=cut,reason=reason,limit=n),support


def rescue(scores, decision, support):
    """Hindsight only. All intermediate unsupported exchanges need evidence."""
    cut,n = decision['cut'],decision['limit']
    assert scores[cut]<scores[-1]
    j = next((i for i in range(cut+1,n+1) if scores[i]>=scores[-1]),None)
    if j is None:
        return dict(deadline=False,brief=False,wrist=False)
    gaps = [(brief,wrist) for ok,brief,wrist in support[cut:j] if not ok]
    assert gaps
    return dict(deadline=True,extra=j-cut,unsupported=len(gaps),
                brief=all(b for b,_ in gaps),wrist=all(b and w for b,w in gaps))


def tapes(record):
    import numpy as np
    u = np.array(record['commands'][0],dtype=int)
    origin = np.asarray(record['params'][110:115])
    start,end = record['lock'],record['length']
    assert start>0 and np.all(u[:start]==origin) and np.all(u[end:]==u[end-1])
    alternatives = np.repeat(u[None,:,:],end-start+1,axis=0)
    for i in range(start,end):
        alternatives[i-start,i:] = u[i-1]
    assert np.max(np.abs(alternatives))<=34 and np.max(np.abs(alternatives-origin))<=34
    assert np.max(np.abs(np.diff(alternatives,axis=1)))<=8
    return alternatives


def one(sim, record, r, clocks, baseline):
    import numpy as np
    assert record['seed']==r['seed'] and record['offer']==r['offer']
    rows = native(r['trace'])
    activation = record['cut']+record['lock']
    assert activation==next(i for i,t in enumerate(r['trace']) if t['started'])
    assert len(rows)==record['length']-record['lock']
    commands = tapes(record)
    np.testing.assert_array_equal(commands[-1]*STEP,[t['issued'] for t in r['trace'][record['cut']:]])
    h = sim(record['params'],commands)
    assert (h[:,-1,3]==0).all()
    scores = np.cumprod((h[:,1:,0]>.05)&(h[:,1:,1]>=.045),axis=1).sum(axis=1).tolist()
    assert scores[-1]==baseline==len(list(desk.powered(r['contacts'])))
    contact = [c[3] for c in record['checks'][0][1:1+baseline]]
    begin = r['trace'][activation]['obs']['now']
    def grade(window=None,ordinary=True):
        decision,support = plan(rows,window,ordinary)
        i = decision['cut']
        decision.update(score=scores[i],before=sum(t>begin+i/30+1.e-9 for t in contact))
        if scores[i]>=3:
            decision['fourth'] = h[i,3].tolist()
            decision['after_hold_ms'] = round(1000*(float(h[i,3,3])-begin-i/30),4)
        changed = np.flatnonzero((commands[i]!=commands[-1]).any(axis=1))
        if changed.size:
            j = int(changed[0])-record['lock']
            assert j>=i
            decision.update(first=j,after=sum(t>begin+j/30+1.e-9 for t in contact))
        else:
            assert scores[i]==baseline
        if scores[i]<baseline:
            decision['rescue'] = rescue(scores,decision,support)
            k = scores[i]+1
            decision.update(failed_contact=k+1,unchanged=h[-1,k].tolist(),held=h[i,k].tolist())
        return decision
    return dict(seed=r['seed'],room=record['group'],offer=r['offer'],active=len(rows),
                original=baseline,scores=scores,activation_ms=round(begin*1000,4),
                missing=[i for i,r in enumerate(rows) if not r['ok']],native=grade(),
                coverage={k:grade(w,False) for k,w in clocks.items()},
                table={k:grade(w) for k,w in clocks.items()})


def stats(pairs):
    from collections import Counter
    pairs = list(pairs)
    lost = [e for r,e in pairs if e['score']<r['original']]
    return dict(n=len(pairs),baseline=sum(r['original'] for r,e in pairs),
                score=sum(e['score'] for r,e in pairs),
                counts=[sum(e['score']>=i for r,e in pairs) for i in range(1,5)],
                original_triples=sum(r['original']>=3 for r,e in pairs),
                displaced_triples=sum(r['original']>=3>e['score'] for r,e in pairs),
                delayed_triples=sum(e.get('after_hold_ms',0)>0 for r,e in pairs),
                gained=sum(max(e['score']-r['original'],0) for r,e in pairs),
                displaced=sum(r['original']-e['score'] for r,e in pairs if e['score']<r['original']),
                opening=[sum(r['original'] for r,e in pairs if not r['offer']),
                         sum(e['score'] for r,e in pairs if not r['offer'])],
                rooms=[sum(e['score'] for r,e in pairs if r['room']==j) for j in range(4)],
                reasons=dict(Counter(e['reason'] for r,e in pairs)),
                changed=sum('first' in e for r,e in pairs),future=sum(e['before'] for r,e in pairs),
                future_after_change=sum(e.get('after',0) for r,e in pairs),
                losses=len(lost),loss_reason=dict(Counter(e['reason'] for e in lost)),
                rescue={k:sum(e['rescue'][k] for e in lost) for k in ('deadline','brief','wrist')})


def summarize(rows,windows):
    out = dict(native=stats((r,r['native']) for r in rows))
    for key in ('coverage','table'):
        out[key] = stats((r,r[key][k]) for r in rows for k in windows)
        out[key]['windows'] = {k:stats((r,r[key][k]) for r in rows) for k in windows}
    return out


def run(modes):
    from . import sliding_impact as fork
    files = [ROOT/'PROTOCOL.md',Path('tests/test_support_hold.py'),SOURCE/'results.json',
             fork.CONTACT,fork.sim.CPP,fork.sim.CPP.with_suffix('.cjs'),fork.sim.FIT,fork.sim.base.SCRIPT]
    files.extend(Path('scripts/continual')/(k+'.py') for k in ('support_prefix','support_hold',
                 'desk_window','renew_motion','response_choice','release_runway','sliding_impact',
                 'fast_impact','early_control','cycle_reach','spin_prefix'))
    pins = {}
    clocks = windows(pins)
    source = json.loads((SOURCE/'results.json').read_bytes())
    results = {}
    with fork.runtime() as sim:
        for mode in modes:
            for panel in PANELS:
                active = source['results'][panel]['comparisons'][mode]['active']
                raw = []
                history = []
                folder = SOURCE/panel/mode/'local'
                for room in range(4):
                    path = folder/f'part-{room}.json.gz'
                    capture = ROOT/f'{panel}_{mode}_{room}.json'
                    for f in (path,folder/'audit.json'):
                        assert sha256(f.read_bytes()).hexdigest()==source['pins'][str(f)]
                    files.extend([path,capture,folder/'audit.json'])
                    part = json.loads(gzip.decompress(path.read_bytes()))
                    assert [r['offer'] for r in part]==list(range(9))
                    assert not any(t['started'] for t in part[-1]['trace'])
                    raw.extend(part[:-1])
                    history.extend(json.loads(capture.read_bytes())['rows'])
                audit = fork.verify(sim,history)
                assert len(history)==32 and audit['branches']==96
                rows = [one(sim,z,r,clocks,active['runs'][str(r['seed'])]) for z,r in zip(history,raw,strict=True)]
                summary = summarize(rows,clocks)
                assert summary['native']['baseline']==active['hits']
                results[panel+'_'+mode] = dict(audit=audit,rows=rows,summary=summary)
                print(panel,mode,audit,[(k,s['score'],s['counts'],s['rescue']) for k,s in summary.items()],flush=True)
    for f in files:
        pins[str(f.resolve().relative_to(Path.cwd()))] = sha256(f.read_bytes()).hexdigest()
    contrasts = {}
    if 'vision' in modes and 'frozen' in modes:
        for panel in PANELS:
            pairs = list(zip(results[panel+'_vision']['rows'],results[panel+'_frozen']['rows'],strict=True))
            for a,b in pairs:
                assert a['seed']==b['seed'] and a['offer']==b['offer']
                if a['offer']==0:
                    assert a==b
            def difference(method, names):
                def value(x,name):
                    if method=='original':
                        return x[method]
                    return (x[method][name] if name else x[method])['score']
                delta = [value(a,k)-value(b,k) for a,b in pairs for k in names]
                return dict(net=sum(delta),gained=sum(max(0,d) for d in delta),
                            displaced=sum(max(0,-d) for d in delta),
                            plus=sum(d>0 for d in delta),minus=sum(d<0 for d in delta))
            contrasts[panel] = {k:difference(k,[None] if k in ('original','native') else clocks)
                                for k in ('original','native','coverage','table')}
    return dict(results=results,pins=pins,clocks=clocks,contrasts=contrasts)


if __name__=='__main__':
    modes = tuple(sys.argv[1:] or ['vision','frozen'])
    doc = run(modes)
    dest = ROOT/'results.json'
    text = json.dumps(doc,sort_keys=True,allow_nan=False)+'\n'
    if dest.exists():
        assert dest.read_text()==text
    else:
        with dest.open('x') as f:
            f.write(text)
    print('CPU seconds',round(cpu(),3))
