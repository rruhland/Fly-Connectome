"""CL1650. Recover every public action and summarize matched native outcomes."""
import json
from pathlib import Path

import numpy as np

from . import pan_transfer as model, pan_transfer_capture as capture, award_pan_score as previous
from .pan_transfer_capture import ROOT, cpu, digest, history, pan, pins

TRIALS = ROOT/'trials.json.gz'


def training():
    """Only the keys and joint codes are needed to reconstruct the decoder."""
    blocks = []
    for i in range(4):
        with np.load(ROOT.parent/'cl908_intercept_memory'/f'train-{i}.npz') as weights:
            blocks.append((weights['keys'],weights['coordinates']))
    return tuple(map(np.vstack,zip(*blocks,strict=True)))


def inspect(trials,saved):
    data = trials['rows']
    bank = training()
    limits = np.asarray(trials['limits'])
    assert len(data)==len(saved['id'])==126
    rows = []
    for j,(panel,i,p,r,award) in enumerate(capture.cases()):
        arms = data[3*j:3*j+3]
        n = min(len(t['q']) for t in arms)
        uid = p['card']['id']
        cue = r['tick']
        outcomes = []
        for k,(entry,d) in enumerate(zip(arms,pan.OFFSETS,strict=True)):
            ix = 3*j+k
            for field,x in dict(panel=panel,game=i,id=uid,offset=d,start=award,cue=cue).items():
                assert entry[field]==saved[field][ix]==x
            before,ref,after = model.commands(bank,p,r,award,d,limits)
            np.testing.assert_array_equal(after,entry['rates'])
            np.testing.assert_allclose(ref,saved['ref'][ix,:5],rtol=0.,atol=1.e-10)
            np.testing.assert_array_equal(entry['q'][0],saved['q'][ix,:5])
            q0 = saved['before'][ix,:cue-award]
            np.testing.assert_array_equal(q0[-1],saved['prev'][ix,:5])
            np.testing.assert_array_equal(q0[0],p['obs'][award][2])
            tests = entry['tests']
            assert [t['height'] for t in tests]==[0.,-.001,.001]
            hits = [t['hit'] for t in tests]
            wins = [t['legal'] for t in tests]
            assert hits==[t['approach'][18]==1 for t in tests]
            assert all(not win or hit for win,hit in zip(wins,hits,strict=True))
            if not d:
                old = p['placements']['delivered'][1]
                assert wins[0]==old['near_landed'] and hits[0]==(old['near_contact'] is not None)
                m = min(len(entry['q']),46,len(p['actions'])-cue,r.get('recovery',cue+46)-cue)
                np.testing.assert_array_equal(after[:m],np.array(p['actions'][cue:cue+m])[:,:5])
                np.testing.assert_array_equal(q0,[o[2] for o in p['obs'][award:cue]])
                np.testing.assert_allclose(entry['q'][:m],[o[2] for o in p['obs'][cue:cue+m]],rtol=0.,atol=1.e-10)
            u = np.vstack((p['actions'][award-1][:5],before,after[:n]))
            q = np.vstack((p['obs'][award-1][2],q0,entry['q'][:n]))
            assert q.shape==u.shape and abs(u).max()<=.8
            exit_record = tests[0]['exit']
            outcomes.append(dict(offset=d,pan=float(ref[0]-p['obs'][award][3][0]),
                motion=previous.motion(u,q),hits=hits,wins=wins,stable=all(wins),
                radius_mm=1000*exit_record[8] if exit_record[1]==1 else None,
                velocity=exit_record[2:5] if exit_record[1]==1 else None))
        rows.append(dict(id=uid,panel=panel,i=i,lead=cue-award,n=n,arms=outcomes))
    assert len({r['id'] for r in rows})==len(rows)==42
    return rows


def totals(rows,j):
    full = [r['arms'][j] for r in rows]
    baseline = [r['arms'][0] for r in rows]
    def changed(condition):
        return [r['id'] for r,a,b in zip(rows,baseline,full,strict=True) if condition(a,b)]
    return dict(offset=pan.OFFSETS[j],hits=np.sum([r['hits'] for r in full],axis=0).tolist(),
        wins=np.sum([r['wins'] for r in full],axis=0).tolist(),stable=sum(r['stable'] for r in full),
        saved=changed(lambda a,b:not a['wins'][0] and b['wins'][0]),
        lost=changed(lambda a,b:a['wins'][0] and not b['wins'][0]),
        stable_gains=changed(lambda a,b:not a['stable'] and b['stable']),
        stable_losses=changed(lambda a,b:a['stable'] and not b['stable']),
        robust=changed(lambda a,b:not a['wins'][0] and b['stable']),
        turns=sum(int(r['motion']['encoder_rapid']) for r in full),
        movement={k:float(np.mean([r['motion'][k] for r in full])) for k in full[0]['motion']})


def summarize(rows):
    panels = {str(panel):[totals([r for r in rows if r['panel']==panel],j) for j in range(3)]
              for panel in capture.PANELS}
    base,reverse,forward = combined = [totals(rows,j) for j in range(3)]
    checks = dict(both=all(panel[2]['wins'][0]>panel[0]['wins'][0] for panel in panels.values()),
                  two=len(forward['robust'])>=2,preserved=not forward['lost'] and not forward['stable_losses'],
                  turns=forward['turns']<=base['turns'],direction=forward['wins'][0]>reverse['wins'][0])
    return dict(rows=rows,panels=panels,combined=combined,checks=checks,advance=all(checks.values()),
                grades=9*len(rows))


def main():
    data = history.load(TRIALS)
    assert all(digest(k)==v for k,v in data['pins'].items())
    with np.load(ROOT/'cuts.npz') as cuts:
        report = summarize(inspect(data,cuts))
    report['pins'] = pins({Path(__file__),Path(previous.__file__),Path(history.__file__),TRIALS})
    report['cpu'] = dict(capture=json.loads((ROOT/'capture.json').read_bytes())['cpu'],
                         native=data['cpu'],score=cpu())
    with (ROOT/'results.json').open('x') as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write('\n')
    for panel,values in dict(report['panels'],all=report['combined']).items():
        for entry in values:
            print(panel,{k:v for k,v in entry.items() if k!='movement'})
    print(report['checks'],report['cpu'])


if __name__=='__main__':
    main()
