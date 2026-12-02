"""Read-only verification for frozen TT328 course recovery."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO

import numpy as np

from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt328_continuous_feedback import CAP, DEV, PLAN, ROOT, SOURCE, STOCK, checked


def durable_prefix(role, *, plan=PLAN, folder=ROOT):
    """Read-only proof of the frozen point-boundary resume, even on an unfinished tape."""
    p=checked(plan); tape=folder/(role+'.json.gz'); d=_read(tape);w=STOCK.weights(tape)
    src=_read(SOURCE); sig=src['rows'][-1]['memory']['after']
    if (d['cards']!=p['assessment'] or d['plan_sha256']!=_hash(plan) or d['carry_sha256']!=_hash(SOURCE)
        or d['mode']!='frozen' or d['cap']!=CAP or len(d['rows'])>len(d['cards'])):
        raise ValueError('Durable rows are not from the stated frozen role, deck and prior')
    rows=[]
    for row,c in zip(d['rows'],d['cards'][:len(d['rows'])],strict=True):
        if row['shot']!=p['shots'][str(c['id'])] or row['memory']['before']!=sig or row['memory']['after']!=sig:
            raise ValueError('Durable command prefix came from the wrong release or movement memory')
        rows.append(dict(id=c['id'],commands_sha256=digest_json(row['actions']),events_sha256=digest_json(row['events'])))
    buf=BytesIO()
    with np.load(STOCK.weights(SOURCE)) as src_w,np.load(w) as tape_w:
        serial=int(src_w['serial'])+len(rows)
        preserved=all(np.array_equal(src_w[k],tape_w[k]) for k in ('states','goals','tags'))
        np.savez_compressed(buf,states=src_w['states'],goals=src_w['goals'],tags=src_w['tags'],serial=serial)
        if (not preserved or int(tape_w['serial'])!=serial or _hash(w)!=d['checkpoint_sha256']
                or sha256(buf.getvalue()).hexdigest()!=d['checkpoint_sha256']):
            raise ValueError('Frozen bank changed or archive and NPZ may be between atomic publications')
    return dict(role=role,complete_points=len(rows),next_card=(None if len(rows)==len(d['cards']) else d['cards'][len(rows)]['id']),
                serial=serial,frozen_checkpoint_sha256=d['checkpoint_sha256'],rows=rows)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--development',action='store_true');a=p.parse_args()
    plan,folder=(DEV,ROOT/'8751') if a.development else (PLAN,ROOT)
    result={r:durable_prefix(r,plan=plan,folder=folder) for r in ('stock','feedback') if (folder/(r+'.json.gz')).exists()}
    _write(folder/'resume-check.json',result)
    print({r:(x['complete_points'],x['next_card'],x['serial']) for r,x in result.items()},flush=True)
