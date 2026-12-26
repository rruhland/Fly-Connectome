from scripts.continual.side_reference import Reference


def test_preserves_stereo_gate_and_packet_presence():
    ref = Reference()
    for j in range(5):
        ref.see(j/30., (16.+.1*j, 24., 20.), (16., 73., 76.))
    assert ref.held == 20. and ref.ratio is None
    assert ref.apply(None, None) is None
    assert ref.apply((16., 73., 18.), None) is None
    packet = dict(y=2., z=1., vz=-1., released=True)
    trial = ref.apply((16., 73., 18.), packet)
    assert trial == dict(y=1.8, z=.9, vz=-.9, released=True)
    assert packet['y'] == 2.


def test_incomplete_view_keeps_original_scale():
    ref = Reference()
    for j in range(5):
        ref.see(j/30., (16., 20.+3*j, 20.), (16., 73., 76.))
    assert ref.held is None
    assert ref.apply((16., 73., 22.), None) is None
    for j in range(6):
        ref.see((6+j)/30., (16., 20., 20.), (16., 73., 76.))
    assert ref.held is None and ref.ratio == 1.


def test_reacquisition_requires_five():
    ref = Reference()
    for j in range(8):
        ref.see(j/30., None if j==3 else (16., 20., 20.), (16., 73., 76.))
    assert ref.held is None
    ref.see(8/30., (16., 20., 20.), (16., 73., 76.))
    assert ref.held == 20.


def test_size_sensitivity_isolated_to_projection():
    from scripts.continual import side_reference_score as score
    run, root = score.run, score.ROOT
    report = run.read(root/'results.json.gz')
    assert report['stats']['original']['horizons'] == [154611,154620,154621]
    assert report['stats']['exchange']['horizons'] == []
    assert report['stats']['exchange']['commands'] == []
    assert report['stats']['uncorrected']['commands'] == [154621]
    peak = 0.
    for g in range(4):
        a, b = [score.old.verified(root/k, score.PANEL, g, {}) for k in ('raw','corrected')]
        for p, q in zip(a, b, strict=True):
            assert p['contacts'] == q['contacts']
            for t, u in zip(p['trace'], q['trace'], strict=True):
                assert t['issued'] == u['issued'] and t['measured'] == u['measured']
                if t['choice']:
                    peak = max(peak, abs(t['choice']['h']-u['choice']['h']))
    assert peak < 1.e-12
