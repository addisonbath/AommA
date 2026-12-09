"""The audit draw: `uniform`, `rate`, `due`, `venues` and `draw`, checked against values worked out by hand.

The rates and the weekly rule are specs/loop-protocol.md's, "The audit". Every expected value here is worked out from
them, not read from the code; where a value comes from a hash or a seeded draw, the test recomputes it with
hashlib or random directly, never by calling the module.
"""

import hashlib
from datetime import datetime, timedelta

import pytest

from aomma.loop import auditdraw
from aomma.loop.loopledger import AuditDrawn, AuditVerdict, Outcome

SEED = 20261208  # the audit seed, as fixed in the plan; checked against the module below
AT = "2026-12-08 12:00:00"
COMMIT = "abc1234"
DEV = [f"v{i:02d}" for i in range(18)]  # 18 dev venues, enough for a draw of 3
AUDITED = ("v00", "v01", "v02")  # the venues of a hand-made audit


def _outcome(proposal: str, result: str, at: str = AT) -> Outcome:
    return Outcome(at=at, commit=COMMIT, proposal=proposal, result=result, reason="hand-made ledger")


def _drawn(proposal: str, at: str = AT) -> AuditDrawn:
    return AuditDrawn(at=at, commit=COMMIT, proposal=proposal, seed=SEED, venues=list(AUDITED))


def _verdict(proposal: str, venue: str, verdict: str = "better", at: str = AT) -> AuditVerdict:
    return AuditVerdict(at=at, commit=COMMIT, proposal=proposal, venue=venue, verdict=verdict,
                        moved_over_5cm=False)


def _uniform_by_hand(proposal: str, salt: str = "audit") -> float:
    """The seeded draw computed here with hashlib, not by the module: the first 8 hex digits of the SHA-256 of
    `f"{SEED}:{proposal}:{salt}"` read as a number, divided by 2**32."""
    digest = hashlib.sha256(f"{SEED}:{proposal}:{salt}".encode()).hexdigest()
    return int(digest[:8], 16) / 2**32


def test_uniform_is_the_first_eight_hex_digits_of_the_sha256_over_two_to_the_32():
    # The first 8 hex digits of sha256(b"20261208:p000:audit") are 680db4cd, which is 1745728717, over 2**32:
    # 0.406459140824154. The seed is the plan's, checked here so a change to it cannot slip through.
    assert auditdraw.SEED == SEED
    expected = _uniform_by_hand("p000")
    assert abs(expected - 0.406459140824154) < 1e-15
    got = auditdraw.uniform(auditdraw.SEED, "p000", "audit")
    assert got == expected
    assert 0.0 <= got < 1.0
    # The same input gives the same value, however many times it is asked.
    assert auditdraw.uniform(auditdraw.SEED, "p000", "audit") == got


def test_rate_is_the_chance_the_outcome_is_audited():
    # accepted, no earlier passed audits: every accepted change is audited while fewer than 5 have passed.
    entries = [_outcome("p0", "accepted")]
    assert auditdraw.rate(entries, "p0") == 1.0  # 0 passed audits, under 5

    # accepted after 5 passed audits precede it: the rate is 0.2. Each earlier proposal is accepted, drawn on
    # three venues and judged better on all three, so all five audits are complete and passed.
    entries = []
    for i in range(5):
        entries += [_outcome(f"a{i}", "accepted"), _drawn(f"a{i}")]
        entries += [_verdict(f"a{i}", venue) for venue in AUDITED]
    entries += [_outcome("p0", "accepted")]
    assert auditdraw.rate(entries, "p0") == 0.2  # 5 passed audits, not under 5

    # accepted where neither earlier audit counts: 2 "worse" of 3 does not pass, and a draw with only 2 verdicts
    # of its 3 venues is not complete, so 0 passed audits precede and the rate stays 1.0.
    entries = [
        _outcome("bad", "accepted"), _drawn("bad"),
        _verdict("bad", "v00", "worse"), _verdict("bad", "v01", "worse"), _verdict("bad", "v02"),
        _outcome("half", "accepted"), _drawn("half"),
        _verdict("half", "v00"), _verdict("half", "v01"),
        _outcome("p0", "accepted"),
    ]
    assert auditdraw.rate(entries, "p0") == 1.0  # 0 of the 2 earlier audits count

    # rejected as the 1st rejected-or-abandoned outcome: the rate is 1/3.
    entries = [_outcome("p0", "rejected")]
    assert auditdraw.rate(entries, "p0") == 1 / 3  # 0 earlier rejections-or-abandonments, under 10

    # rejected as the 11th: 10 earlier rejected-or-abandoned outcomes have been decided, so the rate is 0.1.
    entries = [_outcome(f"r{i}", "rejected") for i in range(10)]
    entries += [_outcome("p0", "rejected")]
    assert auditdraw.rate(entries, "p0") == 0.1  # 10 earlier, not under 10

    # abandoned counts with rejected: 9 rejections and 1 abandonment already decided, so the outcome written
    # next is the 11th and the rate is 0.1.
    entries = [_outcome(f"r{i}", "rejected") for i in range(9)]
    entries += [_outcome("gone", "abandoned")]
    entries += [_outcome("p0", "rejected")]
    assert auditdraw.rate(entries, "p0") == 0.1  # 10 earlier rejected-or-abandoned, not under 10

    # An entry after the outcome never changes its draw: the 5 passed audits written after the acceptance leave
    # its rate at 1.0, and the rejections written after a rejection leave it at 1/3.
    entries = [_outcome("p0", "accepted")]
    for i in range(5):
        entries += [_outcome(f"a{i}", "accepted"), _drawn(f"a{i}")]
        entries += [_verdict(f"a{i}", venue) for venue in AUDITED]
    assert auditdraw.rate(entries, "p0") == 1.0
    entries = [_outcome("p0", "rejected")]
    entries += [_outcome(f"r{i}", "rejected") for i in range(10)]
    assert auditdraw.rate(entries, "p0") == 1 / 3


def test_rate_of_a_proposal_with_no_outcome_is_refused():
    with pytest.raises(LookupError):
        auditdraw.rate([_outcome("other", "accepted")], "p0")


def test_due_draws_every_accepted_change_while_fewer_than_five_have_passed():
    # An accepted outcome with no earlier passed audits is at rate 1.0, and the seeded draw is always under 1.0.
    entries = [_outcome("p0", "accepted")]
    hit, why = auditdraw.due(entries, "p0")
    assert hit
    assert why  # a short sentence saying why


def test_the_weekly_rule_forces_a_draw_when_no_accepted_change_was_drawn_in_seven_days():
    # An accepted outcome at rate 0.2: 5 passed audits were written before it, at 2026-11-20, well outside the
    # 7-day window that ends at the outcome (2026-12-08 12:00). One audit was drawn for an accepted proposal,
    # "old", 3 days or 8 days before the outcome. 3 days is inside the window, so the weekly rule is silent and
    # the answer follows from the uniform draw alone; 8 days is outside, so the rule draws whatever the uniform
    # says. The proposal drawn is one whose uniform is at or over 0.2, so the draw branch alone would not draw
    # it and the weekly rule is what decides.
    outcome_at = datetime(2026, 12, 8, 12, 0, 0)
    proposal = next(f"p{i:03d}" for i in range(200) if _uniform_by_hand(f"p{i:03d}") >= 0.2)
    draw = _uniform_by_hand(proposal)  # 0.4064... for the first id that qualifies, found with hashlib

    def ledger(days_before: int) -> list:
        drawn_at = (outcome_at - timedelta(days=days_before)).strftime("%Y-%m-%d %H:%M:%S")
        entries: list = []
        for i in range(5):
            at = "2026-11-20 00:00:00"
            entries += [_outcome(f"a{i}", "accepted", at=at), _drawn(f"a{i}", at=at)]
            entries += [_verdict(f"a{i}", venue, at=at) for venue in AUDITED]
        entries += [_outcome("old", "accepted", at="2026-11-20 00:00:00"), _drawn("old", at=drawn_at)]
        entries += [_outcome(proposal, "accepted")]
        return entries

    # 3 days before the outcome: inside the window, so the rule is silent and the expected answer follows from
    # the uniform draw, which is over 0.2: the outcome is not drawn.
    hit, _why = auditdraw.due(ledger(3), proposal)
    assert hit == (draw < 0.2)  # 0.4064... is not under 0.2, so this is False
    assert hit is False

    # 8 days before the outcome: outside the window, so the rule forces the draw whatever the uniform says.
    hit, _why = auditdraw.due(ledger(8), proposal)
    assert hit


def test_venues_picks_the_target_first_and_is_unaffected_by_the_callers_order():
    # The target venue is among the three whenever one of the targets is a dev venue, and the three are distinct.
    for i in range(50):
        drawn = auditdraw.venues(DEV, ["v05"], f"p{i:03d}")
        assert len(drawn) == 3
        assert len(set(drawn)) == 3
        assert "v05" in drawn
    # The same draw for dev venues given in another order: the function works on sorted copies.
    assert auditdraw.venues(DEV, ["v05"], "p000") == auditdraw.venues(list(reversed(DEV)), ["v05"], "p000")
    assert auditdraw.venues(DEV, [], "p000") == auditdraw.venues(list(reversed(DEV)), [], "p000")
    # A ValueError with two dev venues, short of a draw of 3.
    with pytest.raises(ValueError):
        auditdraw.venues(["v00", "v01"], [], "p000")


def test_every_dev_venue_is_drawn_at_least_once_over_two_hundred_proposals():
    # 18 dev venues and no target among them, over the 200 proposal ids p000..p199: every venue is drawn at
    # least once, so the draw never starves a venue.
    seen: set[str] = set()
    for i in range(200):
        seen.update(auditdraw.venues(DEV, [], f"p{i:03d}"))
    assert seen == set(DEV)


def test_draw_returns_the_entry_when_due():
    # An accepted proposal with no earlier passed audits is at rate 1.0, so it is always due.
    entries = [_outcome("p0", "accepted")]
    entry = auditdraw.draw(entries, "p0", DEV, [], COMMIT, AT)
    assert entry is not None
    assert entry.proposal == "p0"
    assert entry.seed == SEED
    assert entry.at == AT
    assert entry.commit == COMMIT
    assert len(entry.venues) == 3
    assert len(set(entry.venues)) == 3
    assert set(entry.venues) <= set(DEV)


def test_draw_returns_none_when_not_due():
    # A rejected outcome is at rate 1/3; p000's uniform draw is 0.4064..., over 1/3, so it is not drawn. The
    # weekly rule is for accepted outcomes only, so a rejection has nothing to force.
    assert _uniform_by_hand("p000") > 1 / 3  # 0.4064..., worked out with hashlib above
    entries = [_outcome("p000", "rejected")]
    assert auditdraw.draw(entries, "p000", DEV, [], COMMIT, AT) is None


def test_draw_refuses_a_proposal_already_drawn():
    entries = [_outcome("p0", "accepted"), _drawn("p0")]
    with pytest.raises(ValueError):
        auditdraw.draw(entries, "p0", DEV, [], COMMIT, AT)


def test_a_verdict_given_again_replaces_the_earlier_one():
    # Review addition. "again" is judged worse on v00 and v01, then v01 again as better: its latest verdicts are
    # worse, better, better -> 1 worse, passed. So 1 passed audit precedes p0. (Counting every entry would see 2
    # worse and 0 passed.)
    entries = [_outcome("again", "accepted"), _drawn("again"),
               _verdict("again", "v00", "worse"), _verdict("again", "v01", "worse"), _verdict("again", "v02"),
               _verdict("again", "v01", "better")]
    assert auditdraw.passed_audits(entries) == 1
