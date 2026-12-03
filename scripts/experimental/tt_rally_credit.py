"""Public stroke credit for the fixed near-side table-tennis learner."""


def return_reward(legal, *, received=True):
    """Full credit on the legal landing, independently of the opponent's next action."""
    if not received:
        return None
    return float(bool(legal))


def rally_outcomes(events):
    """Read the native public score stream. The initial near-side feed is unearned.

    Each far legal landing offers one playable ball. Its near-side legal landing
    earns credit immediately. A later far landing proves continued play. A point
    award to the near side after its last legal return identifies a winning shot.
    An unfinished, unreturned offer has no resolved training label.
    """
    offers = []
    for event in events:
        kind = event["kind"]
        if kind == "legal_return":
            if event["side"] == -1:
                if offers and offers[-1]["legal"]:
                    offers[-1]["powered"] = True
                offers.append(dict(public_index=len(offers)+1, legal=False,
                                   powered=False, won_on_return=False, reward=None))
            elif event["side"] == 1 and offers:
                offers[-1]["legal"] = True
                offers[-1]["reward"] = return_reward(True)
        elif kind == "point":
            if offers:
                last = offers[-1]
                if last["legal"]:
                    last["won_on_return"] = event["winner"] == 1
                else:
                    last["reward"] = return_reward(False)
            break
    return offers
