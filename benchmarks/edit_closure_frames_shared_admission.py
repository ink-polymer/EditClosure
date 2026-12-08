"""Apply one public post-read approval identically to all unlocked comparison arms."""


def accepted(before, proposed, position, incumbent, nominee):
    old=before["candidate"][1]
    new=proposed["candidate"][1]
    return (len(old)==len(new) and old[position]==incumbent and new[position]==nominee
            and all(a==b for j,(a,b) in enumerate(zip(old,new,strict=True)) if j!=position))


def revise(before, proposed, position, incumbent, nominee):
    if not accepted(before,proposed,position,incumbent,nominee):
        return before
    prior=before["trippy_mpnet"]
    pointers=list(prior[1]);pointers[position]=nominee
    return {**before,"candidate":proposed["candidate"],"rules_on_independent":proposed["rules_on_independent"],
            "trippy_mpnet":(prior[0],pointers)}


def max_common_advantage(truth, current, incumbent, trippy):
    # On acceptance both outputs equal the same nominee, even if it is wrong.
    # Only an existing one-position TripPy lead can be erased; abstention is free.
    return int(bool(truth) and current==incumbent and trippy==truth and current!=truth)
