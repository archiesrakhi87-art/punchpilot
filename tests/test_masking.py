"""The Masker: names, emails and phone numbers never leave the server."""
import pytest

from shiftsense.masking import EMAIL_TOKEN, PHONE_TOKEN, Masker


@pytest.fixture
def masker(tmp_path):
    csv_file = tmp_path / "employees.csv"
    csv_file.write_text(
        "employee_id,name,email,phone\n"
        "E001,Asha Rao,asha.rao.001@example.com,+91 0012345678\n"
        "E002,Ravi Kumar,ravi.kumar.002@example.com,+91 0087654321\n",
        encoding="utf-8",
    )
    return Masker.from_employees_csv(csv_file)


def test_known_name_becomes_employee_id(masker):
    assert masker.mask_text("Asha Rao missed a punch") == "E001 missed a punch"


def test_name_match_ignores_case(masker):
    assert masker.mask_text("ask ASHA RAO and ravi kumar") == "ask E001 and E002"


def test_known_email_becomes_employee_id(masker):
    assert masker.mask_text("mail ravi.kumar.002@example.com") == "mail E002"


def test_unknown_email_and_phone_are_hidden(masker):
    out = masker.mask_text("call +91 0099988877 or write to someone@another.org")
    assert out == f"call {PHONE_TOKEN} or write to {EMAIL_TOKEN}"


def test_long_digit_run_is_hidden(masker):
    assert masker.mask_text("phone 9876543210") == f"phone {PHONE_TOKEN}"


def test_dates_times_and_ids_are_left_alone(masker):
    text = "E001 P00042 S0001 R001 2026-11-03T05:58 worked 8.00h"
    assert masker.mask_text(text) == text


def test_mask_walks_nested_values(masker):
    value = {"a": ["Asha Rao", {"b": "x +91 0012345678"}], "n": 3, "ok": True, "none": None}
    assert masker.mask(value) == {"a": ["E001", {"b": f"x {PHONE_TOKEN}"}], "n": 3, "ok": True, "none": None}
