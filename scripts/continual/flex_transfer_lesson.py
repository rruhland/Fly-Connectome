"""CL512. Apply a single acquired difference only after its source game."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import rolling_teacher as teacher, rolling_teacher_score as grade, motion_attention
from .rolling_teacher import worker,cuts,engine,digest

ROOT = Path('artifacts/cl512_single_lesson')
ROLES = ('original','change','whole','reverse')


def learn(train,files):
    rows = grade.load(2,files)['rows']
    donor, = [r for r in rows if r['id']==7223 and not r['lag'] and r['flag']=='flex']
    assert donor['game']==2
    (_,p,t,_,r,_), = [case for case in cuts.cases(2,files)
        if case[1]['card']['id']==7223 and case[3]==donor['leg']]
    u = cuts.command(train,p,t,r)
    stride = engine.motor.Motor(False).limits[0,:5]
    coeff = np.array([s[-1] for s in sorted(donor['solutions'],key=lambda s:(s[1],s[2]))])
    assert len(coeff)==7
    return (teacher.movements(u,coeff,r['clock'],stride),u,r['clock'])


def apply(lesson,u,clock):
    paths,base,source_clock = lesson
    def scaled(x):
        return motion_attention.align(x,np.full(len(x),source_clock),clock)
    change = scaled(paths-base)
    all_u = [u,u+change[0],scaled(paths[:1])[0],u-change[0],*(u+change[1:])]
    return np.clip(np.stack(all_u),-.8,.8)


def use(i,train,r):
    if i<=2 or r['revision']['length']<=4:
        return False
    key = np.r_[r['choice']['f'],r['choice']['key']]
    _,d,_ = teacher.warning.overflow(teacher.warning.raw(*train,key),round(r['clock']))
    return bool(d[3]<-1.)


def run(slot):
    files = {Path(__file__),Path(teacher.__file__),Path(grade.__file__),Path(motion_attention.__file__),
             Path(teacher.warning.__file__)}
    train = worker.training(files)
    lesson = learn(train,files)
    write = worker._write
    source = iter(cuts.cases(slot,files))
    def requests(*args):
        return next(source)
    def commands(player,h,case):
        s,p,t,_,r,_ = case
        u = cuts.command(train,p,t,r)
        if not use(int(s['index'][0]),train,r):
            return u[None]
        assert not r['revision']['changed']
        return apply(lesson,u,r['clock'])
    def save(path,d):
        assert next(source,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,d)
    with patch.multiple(engine,source=cuts,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
