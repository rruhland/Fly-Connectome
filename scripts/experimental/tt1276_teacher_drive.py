"""Score two archived teacher retrieval rules on held-launch TT1251 arrivals."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time

import numpy as np

from . import tt1275_fast_practice as audit, tt1280_speed_practice as replay


ROOT = Path('artifacts/tt1276_teacher_drive')


def donors(report, gain, pins):
    root = audit.folder(1245)
    summary = audit.read(root/'summary.json', pins)
    arrivals = report['arrivals']['1189']
    tapes = {}
    records = []
    for item, row in zip(summary['rows'], arrivals, strict=True):
        i = item['i']
        assert i == row['trials']['index'] and item['id'] == row['launch']
        if not item['after']:
            continue
        z = audit.read(root/f'case-{i:02}.json.gz', pins, item['digest'])
        assert z['protocol'] == summary['protocol'] and z['replay']['legal']
        assert z['case']['origin'] == row['source'] and z['case']['leg'] == row['leg']
        assert z['case']['point'] == row['point']
        before = z['history'][19]
        ticks = z['history'][20:14+len(z['tape'])]
        assert len(ticks) == len(z['tape'][6:]) and row['cutoff'] == ticks[0]['x']
        tapes[i] = replay.V.J.direct(gain, before, ticks, z['tape'][6:])
        records.append(dict(i=i, launch=row['launch'], fingerprint=row['fingerprint'],
                            key=row['key'], body=audit.body(ticks[0], before).tolist()))
    return records, tapes


def grade(rows, rule):
    trials = [r['variants'][rule]['legal'] for r in rows]
    return dict(legal=sum(trials), saved=sum(y and not r['original'] for y, r in zip(trials, rows)),
                spoiled=sum(not y and r['original'] for y, r in zip(trials, rows)))


def run(core):
    start = process_time()
    paths = [Path(__file__), Path(audit.__file__), Path(replay.__file__),
             audit.ROOT/'summary.json', replay.ROOT/'summary.json', replay.PLAN, replay.DATA]
    pins = audit.archive.pins(paths)
    report = audit.archive.load(audit.ROOT/'summary.json')
    for path, digest in report['pins'].items():
        assert audit.archive.digest(path) == digest
    rows = {(r['source'], r['point'], r['leg']): r for r in report['arrivals']['1251']}
    model = replay.T.motor('prior')
    bank, drives = donors(report, model.actor.gain, pins)
    cfg = report['cutoffs']
    scale = np.asarray(cfg['body_scale'])
    replay.S.C.worker([core])
    arena = replay.S.M.WORLD[0][0]
    arena.max_steps = 1000000
    sim = replay.cache._env(arena).engine.predict
    outputs = []
    for r, cut in replay.load(model):
        if r['panel'] != 1251:
            continue
        target = rows[(r['f'], r['j'], r['k'])]
        assert target['cutoff'] == r['x'] and target['launch'] == r['launch']
        np.testing.assert_array_equal(target['body'], audit.body(r, dict(q=r['prev'])))
        pt = audit.point(r['f'], r['j'])
        d, _ = replay.cache.H.original(model, pt, r['k'])
        rankings = audit.rank_donors(target, bank, cfg['radius'], scale, cfg['body_limit'])
        choice = [rankings[k]['i'] for k in ('optical', 'combined')]
        with replay.T.course(arena), replay.M.S.enabled(arena), replay.S.C.NEAR.local.partner.enabled([]):
            cut.restore(arena)
            with replay.V.referee(r['latch']):
                scores = replay.E.measure(sim, cut.args, np.stack([d, *(drives[i] for i in choice)]))
        assert scores['legal'][0] == target['paid'] == r['paid']
        variants = {}
        for j, (name, selected) in enumerate(rankings.items(), start=1):
            variants[name] = dict(selected, legal=bool(scores['legal'][j]),
                                  separated=bool(scores['exit'][j, 1]),
                                  outgoing_y=float(scores['exit'][j, 3]))
        outputs.append(dict(source=r['f'], point=r['j'], leg=r['k'], launch=r['launch'],
                            fingerprint=target['fingerprint'], original=target['paid'],
                            variants=variants, fast_deep=audit.fast_deep(target),
                            projected_low=audit.low(target)))
    assert len(outputs) == sum(r['onset_speed'] > 4.25 for r in rows.values())
    assert len({(r['source'], r['point'], r['leg']) for r in outputs}) == len(outputs)
    stats = {}
    for name, group in [('all', outputs), ('fast_deep', [r for r in outputs if r['fast_deep']])]:
        stats[name] = dict(n=len(group), original=sum(r['original'] for r in group),
                           optical=grade(group, 'optical'), combined=grade(group, 'combined'))
    ROOT.mkdir(exist_ok=True)
    audit.archive.write(ROOT/'summary.json', dict(pins=pins, stats=stats, donors=len(bank),
        launches=len({audit.identity(r) for r in bank}), rows=outputs, cpu=process_time()-start,
        rankings_differ=sum(r['variants']['optical']['i'] != r['variants']['combined']['i'] for r in outputs),
        close_optical=sum(r['variants']['optical']['optical'] <= cfg['radius'] for r in outputs),
        close_in_both=sum(r['variants']['combined']['optical'] <= cfg['radius'] and
                          r['variants']['combined']['body'] <= cfg['body_limit'] for r in outputs),
        method='TT1245 verified legal strokes, recorded +6 through stroke end. '
        'Recompute encoder feedback on the TT1251 +6 posture. Keep original '
        'incoming flight and table contact state. Freeze first-neighbor ranking '
        'by public TT1132 optical distance or joint optical and encoder distance. '
        'Exclude each target launch and fingerprint. Include the full TT1280 '
        'TT1251 onset speed group. Single historical responses only. No later '
        'camera feedback, physical body transplant, or fresh-start inference.'))
    print(stats, round(process_time()-start, 2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--core', type=int, default=2)
    run(parser.parse_args().core)
