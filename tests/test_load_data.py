"""Tests for the data cleaning step that every metric depends on."""

import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data


def make_raw_row(**overrides):
    """One valid raw employee row; pass keyword arguments to change fields."""
    row = {
        "employee_id": 1,
        "department": "Sales",
        "age": 30,
        "monthly_income": 5000,
        "job_satisfaction": 3,
        "overtime": "No",
        "travel_frequency": "Rarely",
        "years_at_company": 2,
        "attrition": "No",
    }
    row.update(overrides)
    return row


def test_load_employee_data_reads_all_required_columns():
    df = load_employee_data("data/employees.csv")
    assert len(df) == 30
    for column in REQUIRED_COLUMNS:
        assert column in df.columns


def test_clean_raises_error_when_required_column_is_missing():
    df = pd.DataFrame([make_raw_row()]).drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_clean_standardizes_attrition_labels():
    # Metrics count leavers by matching exactly "Yes", so labels must be fixed here.
    df = pd.DataFrame(
        [
            make_raw_row(employee_id=1, attrition="yes"),
            make_raw_row(employee_id=2, attrition=" YES "),
            make_raw_row(employee_id=3, attrition="no"),
        ]
    )
    cleaned = clean_employee_data(df)
    assert list(cleaned["attrition"]) == ["Yes", "Yes", "No"]


def test_clean_strips_extra_spaces_from_text_columns():
    df = pd.DataFrame([make_raw_row(department="  Sales ", overtime=" Yes", travel_frequency="Frequent ")])
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Sales"
    assert cleaned.loc[0, "overtime"] == "Yes"
    assert cleaned.loc[0, "travel_frequency"] == "Frequent"


def test_clean_fills_missing_values_with_documented_defaults():
    df = pd.DataFrame(
        [
            make_raw_row(
                employee_id=1,
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
            make_raw_row(employee_id=2, monthly_income=4000),
            make_raw_row(employee_id=3, monthly_income=6000),
        ]
    )
    cleaned = clean_employee_data(df)
    assert cleaned.loc[0, "department"] == "Unknown"
    assert cleaned.loc[0, "overtime"] == "No"
    assert cleaned.loc[0, "travel_frequency"] == "Rarely"
    assert cleaned.loc[0, "job_satisfaction"] == 3
    assert cleaned.loc[0, "monthly_income"] == 5000  # median of 4000 and 6000


def test_clean_does_not_change_the_original_data():
    df = pd.DataFrame([make_raw_row(attrition="yes")])
    original = df.copy()
    clean_employee_data(df)
    pd.testing.assert_frame_equal(df, original)
