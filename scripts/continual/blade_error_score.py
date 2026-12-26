"""CL1548. Replay archived decisions without loading native table physics."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import blade_error as model, local_drive, reply_turn, signed_response_archive as archive
from . import signed_response_state_score as split

ROOT = model.ROOT
LOCK = '321d84eb5d2f05d2647e01f0fec26302bcd98c33c0676b65ba76fe664d6b3acd'
PANEL = archive.DATA/'cl488_fresh_revision/online/live-0.json.gz'
TRIALS = archive.DATA/'cl1543_local_drive_play/trials.json.gz'
EARLIER = archive.DATA/'cl1547_reply_turn/results.json'


def local_times(game):
    """Requests run on the game clock while point observations restart at zero."""
    offset = sum(len(point['obs']) for point in game['points'][:-1])
    a,b = game['requests'][:2]
    return offset, a['recovery']+4-offset, b['tick']-offset


def alarms(game):
    offset,lo,tick = local_times(game)
    packets = [row[1] for row in game['points'][-1]['obs'][lo:tick+1]]
    first,turn = [reply_turn.read(packets,m)[0] for m in (False,True)]
    return dict(offset=offset,tick=tick,lead=tick-lo-turn,gain=first-turn)


def analyze(game, row, settings):
    response,pose,shift,limits = settings
    point = game['points'][-1]
    r = game['requests'][1]
    assert r['choice']['f'] == row['key'][:6] and point['card']['id'] == row['id']
    f = np.array(r['choice']['f'])
    timing = alarms(game)
    tick = timing['tick']
    obs = point['obs'][tick:]
    a = model.start(f)
    b = a+model.LEAD+model.WIDTH
    assert a>4 and 'revision' in r
    # Require the prior revision to have happened and the movement to persist.
    assert r.get('recovery',tick+b+timing['offset'])-timing['offset'] >= tick+b
    tape = np.array(point['actions'][tick+a:tick+b])[:,:5]
    q,ref = np.array([v[2:] for v in obs[:b+1]]).transpose(1,0,2)
    k = round(r['clock'])-4
    measured = row['trials'][0]
    np.testing.assert_allclose(q[k-1:k+5],measured['q'][0],rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(ref[k],measured['ref'],rtol=0.,atol=1.e-10)
    future = model.predict(response,q[a-1:a+1],ref[a],tape[None],limits)[0]
    pred = model.projected(future,f,pose,shift)
    delivered = model.projected(q[a:b+1],f,pose,shift)
    seen = model.observed(obs,f,pose,shift)
    late = r['revision'].get('later')
    if late is not None:
        late = dict(at=r['revision']['learned_at'],change=np.subtract(late,f).tolist())
    legal = [t['legal'][0] for t in row['trials']]
    return dict(id=row['id'],game=row['game'],timing=timing,forecast=f.tolist(),later=late,
                legal=legal,hit=measured['hit'][0],predicted=pred,delivered=delivered,seen=seen,
                flag=pred is not None and pred['mm']>1000*model.RADIUS)


def main():
    start = process_time()
    protocol = ROOT/'PROTOCOL.md'
    assert archive.digest(protocol) == LOCK
    practice,_,limits,pose,shift,manifest,sources = split.reverse_split()
    response,_,count = local_drive.acquire(practice,limits)
    files = {Path(__file__),protocol,PANEL,TRIALS,EARLIER,*sources}
    files.update(Path(m.__file__) for m in (split,local_drive,archive,model,model.prior,reply_turn))
    games = archive.read(PANEL)['games']
    cases = archive.read(TRIALS)['rows']
    old = archive.read(EARLIER)['report']['second']
    rows = [analyze(games[r['game']],r,(response,pose,shift,limits)) for r in cases]
    assert len(rows) == len(games) == 24
    corrected = []
    for row in rows:
        orig = old[row['game']]
        assert orig['id'] == row['id']
        if any(orig[k]!=row['timing'][k] for k in ('lead','gain')):
            corrected.append(row['id'])
        print(row['id'],row['timing']['lead'],row['flag'],row['legal'],
              [round(row[k]['mm'],1) if row[k] else None for k in ('predicted','delivered','seen')])
    flagged = [r for r in rows if r['flag']]
    summary = dict(corrected=corrected,flagged=len(flagged),original_wins=sum(r['legal'][0] for r in flagged),
                   stable=sum(all(r['legal']) for r in flagged))
    pins = {str(p.resolve().relative_to(Path.cwd())):archive.digest(p) for p in files}
    result = dict(summary=summary,rows=rows,training=manifest['practice'],intervals=count,
                  pins=pins,cpu=process_time()-start)
    print(summary,result['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
