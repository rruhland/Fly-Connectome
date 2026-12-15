from scripts.continual import lower_base_score as s


def test_body_change_membership_and_losses():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert len(r['probe'])==6 and not r['violations']
    assert r['criteria']==dict(reach=True,promote=False)
    assert r['reached']==[2,7,36]
    assert r['groups']['high']['all_nine']['new']==0
    assert r['groups']['below']['all_nine']['added']==[2,7,19]
    for group in r['groups'].values():
        for k in ('legal','stable','all_nine'):
            v = group[k]
            assert v['old']+len(v['added'])-len(v['lost'])==v['new']
