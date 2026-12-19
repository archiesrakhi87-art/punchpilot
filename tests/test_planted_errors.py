"""The phase 1 goal: the rule engine finds every planted error, with no AI."""
from collections import Counter

from shiftsense.audit import score_swaps, score_timesheets
from shiftsense.checks import ERROR_TYPES
from shiftsense.data import DEFAULT_DATA_DIR
from shiftsense.generate import generate


def test_answer_key_has_120_errors_20_per_type(generated_dir):
    ts = score_timesheets(generated_dir)
    assert len(ts["planted"]) == 120
    assert Counter(k[0] for k in ts["planted"]) == {t: 20 for t in ERROR_TYPES}


def test_engine_finds_all_120_planted_errors(generated_dir):
    ts = score_timesheets(generated_dir)
    assert ts["missed"] == set(), f"missed: {sorted(ts['missed'])}"


def test_engine_flags_nothing_that_was_not_planted(generated_dir):
    ts = score_timesheets(generated_dir)
    assert ts["extra"] == set(), f"extra: {sorted(ts['extra'])}"


def test_all_40_swap_decisions_match(generated_dir):
    sw = score_swaps(generated_dir)
    assert len(sw["right"]) == 40 and sw["wrong"] == []


def test_same_seed_gives_same_data(tmp_path, generated_dir):
    generate(tmp_path, seed=42)
    for name in ("punches.csv", "answer_key_timesheet.csv", "answer_key_swaps.csv"):
        assert (tmp_path / name).read_text() == (generated_dir / name).read_text()


def test_committed_data_folder_also_scores_120():
    # the CSVs in data/ are the ones a reviewer opens on GitHub
    ts = score_timesheets(DEFAULT_DATA_DIR)
    assert len(ts["found"]) == 120 and not ts["missed"] and not ts["extra"]
