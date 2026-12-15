"""CL277. Evaluate the locked prequential choices against the two actual branches."""
from collections import Counter
from pathlib import Path
from . import reply_choices as study,reply_trials as trial
from .reply_choices import ROOT,SIMPLE,ROLES,digest,_read,_write


def summarize(rows,role):
    net = Counter()
    saved,lost = [],[]
    stable = first = used = invalid = changed = 0
    for r,v in rows:
        assert r['index']==v['index'] and r['legal']==v['stock'][0]
        use = r['use'][role]
        used += use
        changed += use!=r['use']['frozen']
        if use:
            invalid += int(bool(v['invalid']))
            y = v['early']
        else:
            y = v['stock']
        delta = int(y[0])-int(v['stock'][0])
        if r['index'][0]%16<5:
            first += delta
        stable += int(all(y))-int(all(v['stock']))
        net[r['launch']] += delta
        key = [r['launch'],r['index'][2]]
        if delta>0:
            saved.append(key)
        if delta<0:
            lost.append(key)
    gain = sum(net.values())
    return dict(used=used,invalid=invalid,changed=changed,saved=saved,lost=lost,gain=gain,
                first_five_gain=first,stable_gain=stable,drop_best=gain-max([0,*net.values()]))


def report():
    src = ROOT/'choices.json'
    d = _read(src)
    files = {src,Path(__file__),Path(study.__file__),Path(trial.__file__)}
    assert all(digest(k)==v for k,v in d['pins'].items())
    cpu = d['cpu']
    for i in range(4):
        f = ROOT/f'cuts-{i}.json'
        files.add(f)
        cpu += _read(f)['cpu']
    panels = []
    all_rows = []
    for i in range(3):
        f = ROOT/f'panel-{i}.json'
        files.add(f)
        data = _read(f)
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        rows = list(zip((r for r in d['rows'] if r['panel']==i),data['rows'],strict=True))
        all_rows += rows
        panels.append({role:summarize(rows,role) for role in (*SIMPLE,*ROLES)})
    pooled = {role:summarize(all_rows,role) for role in (*SIMPLE,*ROLES)}
    assert len(all_rows)==74
    passed = (all(q['carry']['gain']>max(q['frozen']['gain'],0) for q in panels[:2])
              and pooled['carry']['drop_best']>0 and panels[2]['carry']['gain']>=0
              and pooled['carry']['gain']>max(pooled[k]['gain'] for k in ('errors','wins'))
              and pooled['carry']['gain']>=pooled['manual']['gain'] and not pooled['carry']['invalid'])
    return dict(panels=panels,pooled=pooled,ceiling=len(pooled['all']['saved']),passed=passed,cpu=cpu,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['pooled'].items():
        print(k,[p[k]['gain'] for p in d['panels']],v['used'],v['invalid'],v['first_five_gain'],v['stable_gain'])
    print(d['ceiling'],d['cpu'],d['passed'])
