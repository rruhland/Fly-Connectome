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


def test_native_censor_does_not_invent_arm_fault_or_modify_event_tape():
    from scripts.experimental.tt476_teacher_capacity import terminal_metadata
    from scripts.experimental.tt_rally_credit import rally_outcomes

    events=[{"kind":"legal_return","side":-1,"time":399.9}]
    meta,flag=terminal_metadata(events,truncated=True,seconds=400.,clocks=24000)
    assert flag and meta["kind"]=="timeout" and meta["metadata_only"]
    assert rally_outcomes(events)==[dict(public_index=1,legal=False,powered=False,won_on_return=False,reward=None)]
