from scripts.experimental.tt144_retained_ablation import costs, match_groups, phase


def row(serial, turn, count, *, direct=False, offset=0):
    return dict(tag=['live',serial,turn],count=count,phase=phase(turn),leg=turn,midpoint=(serial+offset)*10,
                optical_station_s=[.24-i*.035 for i in range(count)],selected_start_ticks=[77] if direct else [])


def test_paid_groups_have_exact_count_and_phase_and_choose_nearer_controls():
    groups={}
    for j in range(6):
        s=330+5*j
        a=row(s,4 if j==0 else 8,6 if j==2 else 4,direct=True)
        b=row(s,5 if j==0 else 10,a['count'])
        c=row(s+2,b['leg'],b['count'])
        for z in (a,b,c):
            groups[tuple(z['tag'])]=z
    pairs=match_groups(groups)
    assert len(pairs)==6
    for v in pairs:
        a,b=v['direct'],v['matched']
        assert a['tag'][1]==b['tag'][1] and a['count']==b['count'] and a['phase']==b['phase']
        assert a['selected_start_ticks'] and not b['selected_start_ticks']
    assert costs(row(330,4,4),row(330,8,4))==float('inf')
    assert costs(row(330,4,4),row(330,5,5))==float('inf')
