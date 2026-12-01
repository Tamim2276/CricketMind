"""Day 99: a claim to review as data, and the lock for CricClaims. The claims here are
made up; the lock is tested on a made-up set, never on the friends' files."""

import csv

import pytest

from cricketmind_v3.domain.claim_review import (
    KINDS,
    MORE_THAN,
    OVER,
    RANK,
    VALUE,
    ClaimFormError,
    ClaimToReview,
    within,
    written_number,
)
from cricketmind_v3.domain.subject import CricketSubject
from cricketmind_v3.pipeline import lock_claims

X = CricketSubject(player="X", match_format="ODI", innings=2, since="2019")


# the number as written


def test_a_whole_number_stands_for_half_a_unit_either_way():
    number = written_number("52")
    assert (number.low, number.high) == (51.5, 52.5)
    assert within(number, 52.4)
    assert not within(number, 52.6)


def test_a_decimal_is_as_precise_as_it_is_written():
    number = written_number("52.4")
    assert number.low == pytest.approx(52.35) and number.high == pytest.approx(52.45)


def test_about_is_a_tenth_either_way():
    number = written_number("about 50")
    assert number.low == pytest.approx(45.0) and number.high == pytest.approx(55.0)


def test_a_percent_is_a_share():
    number = written_number("8%")
    assert number.value == pytest.approx(0.08)
    assert within(number, 0.084)
    assert not within(number, 0.09)


def test_thousands_and_a_plus():
    assert written_number("1,243").value == 1243.0
    assert written_number("50+").value == 50.0


def test_no_number_is_an_error():
    with pytest.raises(ClaimFormError, match="no number"):
        written_number("lots")


# the claim's rules


def test_each_kind_round_trips():
    assert len(KINDS) == 7
    value = ClaimToReview(
        id="k1",
        words="X averages 52 in ODI chases since 2019",
        metric="batting_average",
        kind=VALUE,
        subject=X,
        number=written_number("52"),
        said_on="2024-03-01",
    )
    assert value.number.text == "52"
    over = ClaimToReview(
        id="k2",
        words="over 60",
        metric="batting_average",
        kind=OVER,
        subject=X,
        number=written_number("60"),
    )
    assert over.kind == OVER
    rank = ClaimToReview(
        id="k3", words="the most runs", metric="runs", kind=RANK, subject=X, rank=1
    )
    assert rank.rank == 1


def test_broken_claims_are_refused():
    with pytest.raises(ClaimFormError, match="needs its number"):
        ClaimToReview(id="k1", words="w", metric="runs", kind=VALUE, subject=X)
    with pytest.raises(ClaimFormError, match="not on the menu"):
        ClaimToReview(
            id="k1", words="w", metric="maidens", kind=RANK, subject=X, rank=1
        )
    with pytest.raises(ClaimFormError, match="other side"):
        ClaimToReview(id="k1", words="w", metric="runs", kind=MORE_THAN, subject=X)
    with pytest.raises(ClaimFormError, match="its place"):
        ClaimToReview(id="k1", words="w", metric="runs", kind=RANK, subject=X, rank=0)
    with pytest.raises(ClaimFormError, match="YYYY-MM-DD"):
        ClaimToReview(
            id="k1",
            words="w",
            metric="runs",
            kind=RANK,
            subject=X,
            rank=1,
            said_on="April",
        )
    with pytest.raises(ClaimFormError, match="YYYY-MM-DD"):
        ClaimToReview(  # the right shape, but no such day
            id="k1",
            words="w",
            metric="runs",
            kind=RANK,
            subject=X,
            rank=1,
            said_on="2025-02-30",
        )
    with pytest.raises(ClaimFormError, match="'k' plus digits"):
        ClaimToReview(id="c1", words="w", metric="runs", kind=RANK, subject=X, rank=1)


# the lock (Day 66's, made to take a second set)

SECRET = "zebracrossing"  # a word in every claim: the lock must never say it


def a_row(part: str, number: int, competition: str = "other") -> dict:
    verdict = {"A": "stands", "B": "umpires_call", "C": "cant_review"}[part]
    row = dict.fromkeys(lock_claims.COLUMNS, "")
    row.update(
        part=part,
        id=f"{part}{number}",
        collector="F1",
        competition=competition,
        language="en",
        claim=f"{SECRET} claim {part}{number}",
        source_type="made" if part == "B" else "post",
        source_link="" if part == "B" else "https://example.org/p",
        said_on="2024-01-01",
        verdict=verdict,
    )
    if part == "A":
        row.update(true_value="52.1", checked_on="2026-12-01")
    if part == "B":
        row.update(breaking_cut="from 2018: 49.0", fair_version="over 45")
    if number % 3 == 0:
        row["verdict_2"] = verdict
    return row


def a_full_set() -> list[dict]:
    rows = []
    for number in range(1, 101):
        competition = "IPL" if number <= 30 else "BPL" if number <= 50 else "T20I"
        rows.append(a_row("A", number, competition))
    for number in range(1, 41):
        rows.append(a_row("B", number))
    for number in range(1, 21):
        rows.append(a_row("C", number))
    return rows


def write_set(folder, rows, name="friend1.csv"):
    raw = folder / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / name, "w", encoding="utf-8", newline="") as out:
        table = csv.DictWriter(out, fieldnames=lock_claims.COLUMNS)
        table.writeheader()
        table.writerows(rows)


def run_lock(folder, tmp_path):
    said = []
    code = lock_claims.lock(
        folder,
        guide=tmp_path / "no_guide.html",
        practice=tmp_path / "no_practice.txt",
        say=said.append,
    )
    return code, said


def test_a_good_set_is_locked_and_only_counts_are_said(tmp_path):
    folder = tmp_path / "claims"
    write_set(folder, a_full_set())
    code, said = run_lock(folder, tmp_path)
    assert code == 0
    assert any(line.startswith("SHA-256: ") for line in said)
    assert "  Part A, ipl: 30" in said and "  Part A, bpl: 20" in said
    for line in said:
        assert SECRET not in line.lower()
    assert lock_claims.claims_are_locked(folder)
    # never written twice
    code, said = run_lock(folder, tmp_path)
    assert code == 1 and "never written again" in said[0]


def test_a_broken_set_is_not_locked_and_says_where(tmp_path):
    rows = a_full_set()
    rows[0]["verdict"] = "maybe"
    rows[2]["verdict_2"] = ""  # row A3 must be checked twice
    rows[100]["verdict"] = "stands"  # B1 must be an umpire's call
    rows[5]["language"] = "bn"  # a Bangla claim needs its translation
    rows[10]["competition"] = "BPL"  # one IPL claim short
    folder = tmp_path / "claims"
    write_set(folder, rows)
    code, said = run_lock(folder, tmp_path)
    assert code == 1
    text = "\n".join(said)
    assert "row 2: the verdict must be one of the four" in text
    assert "row 4: rows divisible by 3 need verdict_2" in text
    assert "every Part B row is umpires_call" in text
    assert "a claim in Bangla needs claim_en" in text
    assert "Part A has 29 IPL claims, fewer than 30" in text
    assert not (folder / lock_claims.FINAL).exists()
    assert SECRET not in text.lower()


def test_a_practice_claim_or_a_guide_example_is_refused(tmp_path):
    rows = a_full_set()
    practice = tmp_path / "practice.txt"
    practice.write_text(f"{rows[7]['claim']} | made up\n", encoding="utf-8")
    guide = tmp_path / "guide.html"
    guide.write_text(f"<p>{rows[8]['claim']}</p>", encoding="utf-8")
    folder = tmp_path / "claims"
    write_set(folder, rows)
    said = []
    assert (
        lock_claims.lock(folder, guide=guide, practice=practice, say=said.append) == 1
    )
    text = "\n".join(said)
    assert "row 9: one of the practice claims" in text
    assert "row 10: copied from the guide's examples" in text
