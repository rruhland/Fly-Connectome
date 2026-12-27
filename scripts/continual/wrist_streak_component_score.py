"""CL1788 follow-up. Reuse the original prior measurements for every comparison."""
from pathlib import Path

from . import wrist_streak as observer, wrist_streak_component as study
from .wrist_streak_component import render, ROOT

MODES = ('original','component','fallback')


def rerate(row, streams, masks):
    frame = streams.get(row['wrist'])
    primary = row['exams']
    output = {mode:{} for mode in MODES}
    for key, baseline in primary.items():
        sample = {} if frame is None else (frame[row['name']] if key == 'original'
                                           else frame['cases'][key])
        new = masks[sample['digest']] if sample else {}
        for mode in MODES:
            item = sample if mode == 'original' or mode == 'fallback' and sample.get('ball') else new
            q = observer.check(row, item.get('ball'), item.get('extent'))
            if mode == 'original':
                assert q == dict(baseline, center=sorted(baseline['center']), both=sorted(baseline['both']))
            output[mode][key] = dict(measured=q['measured'], streak=q['streak'],
                                     match='carry' in q['both'], error=q['error'].get('carry'))
    return dict(seed=row['seed'], index=row['index'], slot=row['slot'], name=row['name'],
                natural=row['natural'], exams=output)


def report(rows):
    def ids(mode, case, field='match'):
        return [[r['seed'], r['slot']] for r in rows if r['exams'][mode][case][field]]
    data = dict(n=len(rows))
    for mode in MODES:
        matches = ids(mode, 'original')
        old = ids('original', 'original')
        subs = [key for key in rows[0]['exams'][mode] if key != 'original']
        data[mode] = dict(measured=len(ids(mode, 'original','measured')), matches=len(matches),
                          gained=[i for i in matches if i not in old],
                          lost=[i for i in old if i not in matches],
                          impostors={key:ids(mode, key) for key in subs})
    return data


def compute():
    results = ROOT/'results.json.gz'
    files = [results, Path(__file__), Path(observer.__file__)]
    data = render.load(results)
    events = []
    for i in study.ROSTER:
        path = ROOT/f'component-{i}.json.gz'
        files.append(path)
        captured = render.load(path)
        assert render.pin(list(map(Path, captured['pins']))) == captured['pins']
        stream = render.load(ROOT/f'view-{i}.json.gz')['stream']
        source = {s['stamp']:s for s in stream}
        for event in data['events']:
            if event['index'] == i:
                events.append(rerate(event, source, captured['records']))
    summary = {}
    for name in ('original','late'):
        rows = [r for r in events if r['name'] == name]
        primary = [r for r in rows if r['index'] < 24 and r['slot'] == 0]
        assert len(primary) == 12
        summary[name] = dict(primary=report(primary),
                             costly=report([r for r in primary if r['index'] < 8]),
                             natural=report([r for r in rows if r['index']<24 and r['natural']]),
                             held=report([r for r in rows if r['index'] >= 24]))
    return dict(events=events, summary=summary, pins=render.pin(files))


if __name__ == '__main__':
    data = compute()
    render.archive(ROOT/'component.json.gz', data)
    print(data['summary']['original']['primary'])
    print('CPU seconds', render.cpu())
