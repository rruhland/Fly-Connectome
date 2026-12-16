"""CL371. Cross donor feedback and recipient settings on disjoint openings."""
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import lesson_repeat as capture,single_lesson_trials as trial
from .lesson_repeat import ROOT,ANGLES,actor,digest,_read,_write
from .single_lesson_trials import job

ROLES = ('frozen','mean','wrist','reverse','direction','geometry','largest','plus','minus','yoked')


def yoke(rows,notes):
    groups = defaultdict(list)
    for i,r in enumerate(rows[:-1]):
        if rows[i+1].get("absent"):
            continue
        groups[r['req']['sign'],notes[i]['error'] is not None].append(i)
    pairs = {}
    for ids in groups.values():
        for j,i in enumerate(ids):
            pairs[i] = ids[j-1]
    return pairs


def updates(note,other):
    wrist = job.change(note,'wrist')[0]
    z = np.array(note['z']).reshape(2,5)
    axis = int(np.argmax(np.linalg.norm(z,axis=0)))
    key = np.eye(5)[axis]
    signed = np.eye(10)[9]*(.065/.075)
    direction = 0. if note['error'] is None else np.sign(note['error'][0])
    return dict(wrist=wrist,reverse=-wrist,direction=signed*direction,
                largest=(z*key).reshape(10),plus=signed,minus=-signed,yoked=job.change(other,'wrist')[0])


def cases(arm,target,files):
    files.update((Path(__file__),Path(capture.__file__)))
    player = actor.Player(arm,'imitate')
    cards = capture.design(files)
    sets = []
    for j in range(3):
        rows = trial.load(ROOT/f'live-{j}.json.gz',files)['rows']
        matrix = np.array(trial.load(job.BANK,files)['matrix'])
        shift = trial.old.load_shift()
        notes = [dict(z=[0.]*10,error=None,angle=0.) if row.get('absent') else
                 job.lesson(player,shift,matrix,row) for row in rows]
        for r,(card,_,sign) in zip(rows,cards,strict=True):
            assert (r['id'],r['req']['sign'])==(card['id'],sign)
        sets.append((rows,notes,yoke(rows,notes)))
    with np.load(ROOT/f'cuts-{target}.npz') as archive:
        indices = [i for i,r in enumerate(sets[target][0]) if not r.get('absent')]
        np.testing.assert_array_equal(archive['index'],indices)
        for m,i in enumerate(indices):
            row = sets[target][0][i]
            s = {k:archive[k][m] for k in archive.files if k!='index'}
            ref = job.initial(player,row)
            def issue(delta=0.,angle=0.,mean=False):
                return job.commands(player,ref,player.mean if mean else player.z+delta,angle)
            base = issue()
            t = row['req']['tick']
            n = min(46,row['req'].get('recovery',t+46)-t,len(row['actions'])-t)
            np.testing.assert_array_equal(np.array(row['actions'][t:t+n])[:,:5],base[:n])
            if i==0:
                yield i,s,row,base[None],[]
                continue
            controls,meta = [],[]
            mean = issue(mean=True)
            for j,(donors,notes,pairs) in enumerate(sets):
                k = pairs[i-1]
                donor,note = donors[i-1],notes[i-1]
                assert donor['id']!=row['id']
                change = updates(note,notes[k])
                u = dict(frozen=base,mean=mean,geometry=issue(angle=note['angle']))
                u.update({r:issue(dz) for r,dz in change.items()})
                controls.extend([u[r] for r in ROLES])
                meta.append(dict(source=j,id=donor['id'],hit=donor['hit'],side=donor['side'],absent=donor.get('absent',False),
                                 lesson=note,yoked=donors[k]['id'],half=donor['req']['sign']))
            yield i,s,row,np.stack(controls),meta


def context():
    return patch.multiple(trial,ROOT=ROOT,ROLES=ROLES,cases=cases)


if __name__=='__main__':
    with context():
        trial.run(int(sys.argv[1]))
