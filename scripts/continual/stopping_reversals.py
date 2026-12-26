"""CL1535. Isolate rapid measured turns under unchanged public commands."""
import json
from pathlib import Path
import subprocess
import numpy as np
from . import stopping_play_score as play
from .stopping_play_score import audit,job,law

ROOT = Path('artifacts/cl1535_reversal_source')
MODES = ('base','guard','instant')
POLARITY = ('recorded','absent','inverted')


def events(q):
    out = []
    for j,s in enumerate((np.diff(q,axis=0)*30).T):
        idx = np.flatnonzero(abs(s)>audit.motion.THRESHOLD)
        turns = idx[1:][np.diff(np.sign(s[idx]))!=0]
        for a,b in zip(turns,turns[1:]):
            if b-a<=3:
                out.append([j,int(a),int(b),float(s[a]),float(s[b])])
    return out


def replay(rows,g,sign):
    with job.condition(g,'uniform','base',[]) as run:
        alternate = run.play.job.run.alternate(g)
    tape = [v for r in rows for phase in (r['warm'],r['idle'],r['prefix']['prep'],r['trace']) for v in phase]
    payload = dict(pause=True,sign=sign,mechanics=alternate,commands=[t['issued'] for t in tape])
    result = json.loads(subprocess.check_output(['node','-e',audit.REPLAY],input=json.dumps(payload),text=True))
    if sign==rows[0]['sign']:
        assert [x[1] for x in result]==[v['measured'] for v in tape]
    out = []
    index = 0
    for r in rows:
        index += len(r['warm'])+len(r['idle'])+len(r['prefix']['prep'])
        out.append(np.array([x[1] for x in result[index:index+len(r['trace'])]]))
        index += len(r['trace'])
    assert index==len(result)
    return out


def main():
    ref = job.ROOT/'results.json'
    files = [Path(__file__),ref,ROOT/'PROTOCOL.md',Path(play.__file__),Path(job.__file__),Path(audit.__file__),
             Path(audit.motion.__file__)]
    files.extend(Path('scripts/continual')/(k+'.cjs') for k in ('session_play','elbow_actuator','recall_plant',
                                                               'recorded_motion','repeat_settling'))
    data = {}
    original = json.loads(ref.read_bytes())['panels']
    for clock in job.CLOCKS:
        rows = []
        for g in range(4):
            tapes = {m:play.read(g,clock,m) for m in MODES}
            files.extend(job.path(g,clock,m) for m in MODES)
            actual = tapes['base'][0]['sign']
            traces = {m:[replay(t,g,sign) for sign in (actual,0,-actual)] for m,t in tapes.items()}
            for j in range(4):
                window = audit.interval(tapes['instant'][j])&audit.interval(tapes['base'][j])
                start,end = min(window)-1,max(window)+1
                pair = slice(start,end)
                full = slice(start,end+4)
                row = dict(seed=tapes['base'][j]['seed'],start=start,end=end)
                for m in MODES:
                    issued = np.array([x['issued'] for x in tapes[m][j]['trace']])
                    row[m] = {k:dict(active=events(a[j][pair]),extended=events(a[j][full]))
                              for k,a in zip(POLARITY,traces[m],strict=True)}
                    row[m]['requested'] = events(issued[pair])
                rows.append(row)
        stats = {}
        for m in MODES:
            stats[m] = {}
            for k in POLARITY:
                found = [x for r in rows for x in r[m][k]['active']]
                stats[m][k] = dict(rapid=len(found),axes=[sum(x[0]==i for x in found) for i in range(5)],
                              extended=sum(len(r[m][k]['extended']) for r in rows))
            if m!='guard':
                assert stats[m]['recorded']['rapid']==original[clock]['stats'][m]['paired']['measured']['fast']
            print(clock,m,stats[m],flush=True)
        data[clock] = dict(stats=stats,rows=rows)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(panels=data,pins=law.source.pins(files),cpu=job.base.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
