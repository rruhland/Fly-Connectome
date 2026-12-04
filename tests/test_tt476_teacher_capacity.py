from scripts.experimental.tt476_teacher_capacity import public_receipt_windows


def test_event_assignment_counts_public_winners_and_resolved_misses():
    events=[
        {"kind":"legal_return","side":1,"time":.2},  # launch, not a reply
        {"kind":"contact","side":-1,"time":.5},
        {"kind":"legal_return","side":-1,"time":.9},
        {"kind":"legal_return","side":1,"time":1.5},
        {"kind":"legal_return","side":-1,"time":2.2},
        {"kind":"point","time":2.7,"winner":-1},
    ]
    a,b=public_receipt_windows(events)
    assert a["public_slot"]==1 and a["end"]==1.5
    assert b["public_slot"]==2 and b["end"]==2.7
    assert public_receipt_windows(events)==public_receipt_windows([v for v in events if v["kind"]!="contact"])
