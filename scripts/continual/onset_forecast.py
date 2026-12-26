"""CL1125. Diagnose denied starts and camera timing without issuing a decision."""
from collections import Counter
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
from statistics import mean
from time import process_time
from hashlib import sha256

from . import start_visibility as evidence

ROOT = Path('artifacts/cl1125_departure_clock')
MODES = ('equal','setup','first','carry')


@dataclass
class Clock:
    """Forecast apparent wrist minus side onset time, in milliseconds."""
    delay: float
    first: float | None = None
    total: float = 0.
    n: int = 0

    def predict(self):
        return dict(equal=0.,setup=self.delay,first=self.delay if self.first is None else self.first,
                    carry=(self.delay+self.total)/(1+self.n))

    def observe(self,tracks):
        if not tracks or any(x['broken'] or x['began'] is None for x in tracks):
            return None
        side,wrist = tracks
        gap = 1000*(wrist['began']-side['began'])
        if self.first is None:
            self.first = gap
        self.total += gap
        self.n += 1
        return gap


def inspect(row,clock):
    record = evidence.inspect(row)
    tracks = record['clearance_tracks']
    before = clock.n
    forecast = clock.predict()
    gap = clock.observe(tracks)
    failure = record['stage']
    if failure=='after_clearance' and tracks:
        broken = [name for name,t in zip(('side','wrist'),tracks) if t['broken']]
        if broken:
            failure = 'broken_'+'_'.join(broken)
        elif gap is None:
            failure = 'missing_onset'
        elif abs(gap)>60:
            failure = 'onset_difference'
        else:
            failure = 'other_veto'
    return dict(seed=record['seed'],held=record['held'],stage=failure,n=before,
                observed=gap,forecast=forecast,paired=record['paired'],seen=record['seen'])


def error(rows):
    complete = [r for r in rows if r['observed'] is not None]
    if not complete:
        return dict(n=0)
    return dict(n=len(complete),**{k:mean(abs(r['observed']-r['forecast'][k]) for r in complete)
                                   for k in MODES})


def evaluate(sessions):
    archive = []
    for rows in sessions:
        clock = Clock(rows[0]['wrist_ms']-rows[0]['delay_ms'])
        assert [r['offer'] for r in rows]==list(range(9))
        assert all(r['wrist_ms']-r['delay_ms']==clock.delay for r in rows)
        archive.append([inspect(r,clock) for r in rows])
    drops = [r for s in archive for r in s if not r['held']]
    waits = [r for s in archive for r in s if r['held']]
    later = error([r for r in drops if r['n']])
    return dict(rows=archive,stages=dict(Counter(r['stage'] for r in drops)),
                waits=dict(Counter(r['stage'] for r in waits)),first=error([s[0] for s in archive]),
                later=later,all=error(drops),by_setup=[error(s[:-1]) for s in archive],
                improved=later['carry']<min(later[k] for k in MODES[:-1]))


def main():
    t = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(evidence.__file__)}
    reports = {}
    for label,folder in [('previous','cl1096_drifting_desk'),('old','cl1124_setup_transfer/old'),
                         ('center','cl1124_setup_transfer/center')]:
        sessions = []
        for g in range(4):
            p = ROOT.parent/folder/f'part-{g}.json.gz'
            files.add(p)
            with gzip.open(p) as f:
                sessions.append([r for r in json.load(f) if r['role']=='carry'])
        panel = reports[label] = evaluate(sessions)
        print(label,panel['stages'],panel['waits'],panel['later'])
    d = dict(reports=reports,passed=all(s['improved'] for s in reports.values()),
             pins={str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in files},
             cpu=process_time()-t)
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
