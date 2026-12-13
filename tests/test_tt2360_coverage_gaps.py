import sys

limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,limit))
from scripts.experimental import tt2367_reach_audit as A
from scripts.experimental.tt4_transfer_trial import _read
sys.setrecursionlimit(limit)

X = A.X
U,G,H = X.U,X.G,X.H


def test_measured_contacts_and_postbounce_window():
    s = U.report()
    assert s==_read(U.ROOT/'summary.json')
    a,b = s['groups'].values()
    assert [a['arrivals'],a['paired'],a['face_paired']]==[5,186,125]
    assert [b['arrivals'],b['hits'],b['face'],b['face_won'],b['paired']]==[9,1895,557,27,0]
    assert b['with_face']==7 and b['with_face_win']==2
    assert b['shift_losses']==b['still_face']+b['now_rim']+b['miss']==189
    assert b['lead_by_arrival']<a['lead_by_arrival']
    assert s['rows'][1]['transfer']['face']==199 and s['rows'][1]['transfer']['won']==0


def test_access_screen_and_local_probe():
    s = G.report()
    assert s==_read(G.ROOT/'summary.json')
    assert list(s['stats']['gap'].values())==[9,9,6,5,2]
    s = H.report()
    assert s==_read(H.ROOT/'summary.json') and not s['passed']
    assert [v['won']['n'] for v in s['stats']['gap'].values()]==[39,28,15]
    assert s['stats']['gap']['fit']['face_paired']==dict(n=3,ids=[4])
    assert s['stats']['covered']['fit']['paired']['n']==42


def test_native_return_certificates():
    s = A.report()
    assert s==_read(A.ROOT/'summary.json')
    assert s['n']==14 and s['awards']==13 and s['unresolved']==[[9990,3]]
    assert s['error']<1.e-7 and s['paired']==6 and s['own']==8
    assert all(v['attempts']==256 and v['won']==0 for v in s['attempts'].values())
