"""The live demo loop from the terminal: .env loading, the manager's order of approvals, and apply."""
import os

import pytest

from punchpilot import envfile
from punchpilot.envfile import SKIP_ENV, load_env_file, parse_env
from punchpilot.manager import main as manager_main
from punchpilot.ticket_agent import main as jira_main


# ---------------------------------------------------------------- .env

def test_parse_env_reads_names_and_values_only():
    text = ("# a comment\n\nPUNCHPILOT_JIRA_SITE=https://x.atlassian.net\n"
            "export GROQ_API_KEY = 'abc def'\nPUNCHPILOT_JIRA_EMAIL=me@example.com   # who\n"
            'QUOTED="has # inside"\nlower=no\nnot a line\n=nothing\nEMPTY=\n')
    assert parse_env(text) == {"PUNCHPILOT_JIRA_SITE": "https://x.atlassian.net", "GROQ_API_KEY": "abc def",
                               "PUNCHPILOT_JIRA_EMAIL": "me@example.com", "QUOTED": "has # inside", "EMPTY": ""}


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv(SKIP_ENV, raising=False)
    for name in ("PP_TEST_ONE", "PP_TEST_TWO"):
        monkeypatch.delenv(name, raising=False)
    yield monkeypatch
    for name in ("PP_TEST_ONE", "PP_TEST_TWO"):
        os.environ.pop(name, None)


def test_env_file_in_the_current_folder_is_loaded_without_overriding(clean_env, tmp_path):
    (tmp_path / ".env").write_text("\ufeffPP_TEST_ONE=from-file\nPP_TEST_TWO=from-file\n", encoding="utf-8")
    clean_env.setenv("PP_TEST_TWO", "from-shell")
    clean_env.chdir(tmp_path)
    assert load_env_file() == ["PP_TEST_ONE"]
    assert os.environ["PP_TEST_ONE"] == "from-file" and os.environ["PP_TEST_TWO"] == "from-shell"


def test_env_file_is_skipped_when_asked(clean_env, tmp_path):
    (tmp_path / ".env").write_text("PP_TEST_ONE=x\n")
    clean_env.setenv(SKIP_ENV, "1")
    assert load_env_file(start=tmp_path) == [] and "PP_TEST_ONE" not in os.environ


def test_a_dot_env_dot_txt_gets_a_hint_and_is_not_read(clean_env, tmp_path, capsys):
    (tmp_path / ".env.txt").write_text("PP_TEST_ONE=x\n")
    clean_env.setattr(envfile, "REPO_ROOT", tmp_path / "nowhere")
    assert load_env_file(start=tmp_path) == [] and "PP_TEST_ONE" not in os.environ
    assert "rename it to .env" in capsys.readouterr().err


def test_values_are_never_printed(clean_env, tmp_path, capsys):
    (tmp_path / ".env").write_text("PP_TEST_ONE=very-secret-value\n")
    load_env_file(start=tmp_path)
    out = capsys.readouterr()
    assert "very-secret-value" not in out.out + out.err


# ---------------------------------------------------------------- the approval order and apply

def test_answer_waits_for_its_fix_then_apply_writes_it(tmp_path, capsys):
    db = str(tmp_path / "approvals.db")
    assert jira_main(["--approvals", db, "check", "KAN-1", "--fake"]) == 0
    out = capsys.readouterr().out
    assert "C0001 pending: punch_correction" in out and "C0002 pending: ticket_update KAN-1" in out

    assert manager_main(["--db", db, "approve", "C0002", "--manager", "M001"]) == 1
    assert "decide C0001 first" in capsys.readouterr().out

    assert manager_main(["--db", db, "approve", "C0001", "--manager", "M001", "--note", "checked"]) == 0
    assert manager_main(["--db", db, "approve", "C0002", "--manager", "M001", "--note", "checked"]) == 0
    capsys.readouterr()
    assert jira_main(["--approvals", db, "apply", "--fake"]) == 0
    out = capsys.readouterr().out
    assert "'moved_to': 'Done'" in out and "1 ticket update(s) written to Jira, 0 skipped." in out


def test_a_rejected_answer_can_be_decided_before_its_fix(tmp_path, capsys):
    db = str(tmp_path / "approvals.db")
    jira_main(["--approvals", db, "check", "KAN-1", "--fake"])
    assert manager_main(["--db", db, "reject", "C0002", "--manager", "M001", "--note", "not now"]) == 0


def _approved_kan1(tmp_path, capsys):
    db = str(tmp_path / "approvals.db")
    jira_main(["--approvals", db, "check", "KAN-1", "--fake"])
    manager_main(["--db", db, "approve", "C0001", "--manager", "M001"])
    manager_main(["--db", db, "approve", "C0002", "--manager", "M001"])
    capsys.readouterr()
    return db


def test_a_failed_move_after_the_comment_is_never_posted_twice(tmp_path, capsys, monkeypatch):
    """Live run, Dec 27: an answer was posted again on every rerun because a later step failed."""
    from punchpilot import jira

    db = _approved_kan1(tmp_path, capsys)
    def no_move(self, key, status):
        raise jira.JiraError(f"{key} has no move to {status!r} from its current status")
    monkeypatch.setattr(jira.FakeJira, "move_to", no_move)
    assert jira_main(["--approvals", db, "apply", "--fake"]) == 0
    out = capsys.readouterr().out
    assert "finish it in Jira by hand" in out and "1 ticket update(s) written to Jira, 0 skipped." in out
    assert "'labels': ['punchpilot-checked']" in out

    assert jira_main(["--approvals", db, "apply", "--fake"]) == 0
    assert "0 ticket update(s) written to Jira, 0 skipped." in capsys.readouterr().out
    assert manager_main(["--db", db, "verify"]) == 0


def test_when_nothing_reached_jira_the_next_apply_tries_again(tmp_path, capsys, monkeypatch):
    from punchpilot import jira

    db = _approved_kan1(tmp_path, capsys)
    real = jira.FakeJira.add_comment
    def down(self, key, text):
        raise jira.JiraError("Jira could not be reached: TimeoutError")
    monkeypatch.setattr(jira.FakeJira, "add_comment", down)
    assert jira_main(["--approvals", db, "apply", "--fake"]) == 0
    assert "0 ticket update(s) written to Jira, 1 skipped." in capsys.readouterr().out

    monkeypatch.setattr(jira.FakeJira, "add_comment", real)
    assert jira_main(["--approvals", db, "apply", "--fake"]) == 0
    assert "1 ticket update(s) written to Jira, 0 skipped." in capsys.readouterr().out
