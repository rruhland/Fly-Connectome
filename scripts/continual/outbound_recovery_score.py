"""Paired whole games. Earlier position control can change later awards and cues."""
from pathlib import Path
import numpy as np
from . import outbound_recovery as job,unassisted_score as audit,contact_warning as warning
from .outbound_recovery import ROOT,SOURCES,game,old,replay,digest,_read,_write

ROLES = ('outbound','receipt','hold')


def paths(role,k):
    if role=='hold':
        return (game.ROOT if k<2 else old.ROOT/'hold'),k%2,False
    if role=='receipt' and k>=2:
        return old.ROOT/'ready',k%2,False
    return ROOT/role,k,True


def exposure(groups,arm,actor,shift):
    leads,distances = [],[]
    warned = missed = true = 0
    for g in groups:
        p, = g['points']
        for j,r in enumerate(g['requests']):
            if not j:
                continue
            t = r['tick']
            if 'recovery' in g['requests'][j-1]:
                paid = max(i for i,v in enumerate(p['obs'][:t+1]) if v[0])
                leads.append(paid-g['requests'][j-1]['recovery'])
            _,x,q,ref = p['obs'][t]
            distances.append(float(np.linalg.norm(np.subtract(q,p['obs'][0][2]))))
            target = warning.request(actor,arm,dict(x=x,q=q,ref=ref),r)
            pred = warning.predict(actor,arm,shift,target,p['obs'][t:t+int(r['clock']-8)+1])
            label = p['placements']['delivered'][j]['near_contact'] is None
            signal = pred['forecasts']['online']['radius']>warning.RADIUS
            warned += int(signal)
            missed += int(label)
            true += int(label and signal)
    return dict(lead=leads,distance=distances,misses=missed,warnings=warned,detected=true)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body,tt1188_switch_witness as w
    arm,actor = body.Arm(),game.motor.Motor(False)
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    with np.load(warning.optics.gap.DATA) as z:
        shift = z['shift']
    files = {Path(__file__),warning.optics.gap.DATA,game.motor.BANK,body.MODEL}
    files.update(Path(m.__file__) for m in (job,replay,game,audit,audit.audit,warning))
    groups = {}
    prefixes = {}
    cpu = 0.
    for role in ROLES:
        groups[role] = []
        for k in range(4):
            folder,local,new = paths(role,k)
            src,proof = folder/f'live-{local}.json.gz',folder/f'replay-{local}.json'
            files.update((src,proof))
            data,checks = _read(src),_read(proof)
            for d in (data,checks):
                assert all(digest(f)==v for f,v in d['pins'].items())
                if new:
                    cpu += d['cpu']
            assert data['online']
            deck = _read(SOURCES[k//2](k%2))['deck']
            if new:
                index = k+4*int(role=='receipt')
                assert data['index']==checks['index']==index
                with job.context(index):
                    replay.reissue(arm,data,deck,ready)
            elif k>=2:
                with old.context('hold' if role=='hold' else 'ready'):
                    replay.reissue(arm,data,deck,ready)
            else:
                replay.reissue(arm,data,deck,ready)
            for g,cases in zip(data['games'],checks['proofs'],strict=True):
                assert g['complete'] and g['points'][-1]['reason']=='arm_fault'
                for p,c in zip(g['points'],cases,strict=True):
                    assert w.digest_json(p['events'])==c['events'] and w.digest_json(p['placements'])==c['placements']
                    assert c['count']['closing']==p['closing_count']
                p = g['points'][0]
                first = p['obs'][:g['requests'][0]['tick']+1]
                assert prefixes.setdefault(p['card']['id'],first)==first
            groups[role].extend(data['games'])
    assert len(prefixes)==16
    sets = []
    for part in (slice(0,8),slice(8,16),slice(None)):
        stats = {}
        for role,games in groups.items():
            section = games[part]
            v = stats[role] = audit.summary(section)
            v.pop('passes')
            v.update(exposure(section,arm,actor,shift))
            if role!='outbound':
                diff = np.subtract(stats['outbound']['scores'],v['scores'])
                v['outbound_change'] = dict(gain=int(diff.sum()),longer=int((diff>0).sum()),shorter=int((diff<0).sum()))
        sets.append(stats)
    passed = all(all(s[k]['outbound_change']['gain']>0 for k in ROLES[1:]) and
                 s['outbound']['zeros']<=s['hold']['zeros'] for s in sets[:2])
    return dict(cpu=cpu,passed=passed,sets=sets,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['passed'])
    for group in d['sets']:
        for k,v in group.items():
            print(k,v['scores'],v['total'],v['zeros'],v['later'],np.median(v['distance']),
                  [v[x] for x in ('misses','warnings','detected')],v['lead'])
