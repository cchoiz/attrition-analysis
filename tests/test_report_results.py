"""Checks against the real BrightPath dataset.

These lock in the headline numbers HR sees in the report. If one of these
fails, either the data changed or a calculation changed - both are worth
a closer look before sharing results.
"""

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def employees():
    return clean_employee_data(load_employee_data("data/employees.csv"))


def test_overall_attrition_rate(employees):
    assert attrition_rate(employees) == 43.33


def test_department_results(employees):
    result = attrition_by_department(employees)
    assert list(result["department"]) == ["Sales", "Support", "HR", "IT", "Operations", "Finance"]
    assert list(result["attrition_rate"]) == [60.0, 60.0, 40.0, 40.0, 40.0, 20.0]


def test_overtime_results(employees):
    result = attrition_by_overtime(employees).set_index("overtime")
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "attrition_rate"] == 0.0


def test_income_results(employees):
    result = average_income_by_attrition(employees).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 4415.38
    assert result.loc["No", "avg_monthly_income"] == 6311.76


def test_satisfaction_results(employees):
    result = satisfaction_summary(employees)
    assert list(result["attrition_rate"]) == [100.0, 100.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Consistency checks: every table should describe the same 30 people.
# ---------------------------------------------------------------------------

def test_every_breakdown_accounts_for_all_employees_and_leavers(employees):
    total_employees = len(employees)
    total_leavers = (employees["attrition"] == "Yes").sum()

    tables = [
        attrition_by_department(employees).rename(columns={"employees": "headcount"}),
        attrition_by_overtime(employees).rename(columns={"employees": "headcount"}),
        satisfaction_summary(employees).rename(columns={"total_employees": "headcount"}),
    ]
    for table in tables:
        assert table["headcount"].sum() == total_employees
        assert table["leavers"].sum() == total_leavers


def test_all_rates_are_valid_percentages(employees):
    rates = pd.concat(
        [
            attrition_by_department(employees)["attrition_rate"],
            attrition_by_overtime(employees)["attrition_rate"],
            satisfaction_summary(employees)["attrition_rate"],
        ]
    )
    assert rates.between(0, 100).all()
    assert 0 <= attrition_rate(employees) <= 100
