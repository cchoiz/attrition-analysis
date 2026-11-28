"""Unit tests for the attrition metrics.

Each test uses a tiny hand-made table where the right answer is easy to
count by hand, so a wrong number points straight at a logic problem.
"""

import pandas as pd

from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


def make_employees():
    """Eight employees across three departments.

    Sales:   3 people, 2 left -> 66.67%
    HR:      3 people, 1 left -> 33.33%
    Finance: 2 people, 0 left ->  0.00%
    Overall: 8 people, 3 left -> 37.5%
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR", "Finance", "Finance"],
            "overtime": ["Yes", "Yes", "No", "Yes", "No", "No", "No", "No"],
            "job_satisfaction": [1, 2, 3, 2, 4, 4, 3, 4],
            "monthly_income": [3000, 4000, 6000, 5000, 7000, 8000, 9000, 10000],
            "attrition": ["Yes", "Yes", "No", "Yes", "No", "No", "No", "No"],
        }
    )


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_returns_expected_percent():
    assert attrition_rate(make_employees()) == 37.5


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everyone_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_on_empty_data_returns_zero():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_returns_expected_columns():
    result = attrition_by_department(make_employees())
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_returns_correct_numbers():
    result = attrition_by_department(make_employees()).set_index("department")

    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 66.67

    assert result.loc["HR", "employees"] == 3
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 33.33

    assert result.loc["Finance", "employees"] == 2
    assert result.loc["Finance", "leavers"] == 0
    assert result.loc["Finance", "attrition_rate"] == 0.0


def test_attrition_by_department_lists_highest_rate_first():
    result = attrition_by_department(make_employees())
    assert list(result["department"]) == ["Sales", "HR", "Finance"]


def test_department_ties_are_sorted_alphabetically():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Support", "Sales", "IT", "HR"],
            "attrition": ["Yes", "Yes", "No", "No"],
        }
    )
    result = attrition_by_department(df)
    assert list(result["department"]) == ["Sales", "Support", "HR", "IT"]


def test_department_counts_rows_with_missing_employee_id():
    # 3 employees, 2 left. Missing IDs must not shrink the headcount.
    df = pd.DataFrame(
        {
            "employee_id": [1, None, None],
            "department": ["Sales", "Sales", "Sales"],
            "attrition": ["Yes", "Yes", "No"],
        }
    )
    result = attrition_by_department(df)
    assert result.loc[0, "employees"] == 3
    assert result.loc[0, "attrition_rate"] == 66.67


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_returns_expected_columns():
    result = attrition_by_overtime(make_employees())
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_returns_correct_numbers():
    # Overtime "Yes": employees 1, 2, 4 -> all 3 left -> 100%
    # Overtime "No":  5 employees      -> 0 left     -> 0%
    result = attrition_by_overtime(make_employees()).set_index("overtime")

    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 3
    assert result.loc["Yes", "attrition_rate"] == 100.0

    assert result.loc["No", "employees"] == 5
    assert result.loc["No", "leavers"] == 0
    assert result.loc["No", "attrition_rate"] == 0.0


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_returns_correct_averages():
    # Leavers: 3000, 4000, 5000 -> 4000
    # Stayers: 6000, 7000, 8000, 9000, 10000 -> 8000
    result = average_income_by_attrition(make_employees()).set_index("attrition")
    assert list(result.columns) == ["avg_monthly_income"]
    assert result.loc["Yes", "avg_monthly_income"] == 4000.0
    assert result.loc["No", "avg_monthly_income"] == 8000.0


def test_average_income_rounds_to_two_decimals():
    df = pd.DataFrame({"monthly_income": [1000, 1000, 1001], "attrition": ["Yes", "Yes", "Yes"]})
    result = average_income_by_attrition(df)
    assert result.loc[0, "avg_monthly_income"] == 1000.33


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_returns_expected_columns():
    result = satisfaction_summary(make_employees())
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_returns_correct_numbers():
    # Score 1: 1 person,  1 left -> 100%
    # Score 2: 2 people,  2 left -> 100%
    # Score 3: 2 people,  0 left ->   0%
    # Score 4: 3 people,  0 left ->   0%
    result = satisfaction_summary(make_employees()).set_index("job_satisfaction")

    assert list(result["total_employees"]) == [1, 2, 2, 3]
    assert list(result["leavers"]) == [1, 2, 0, 0]
    assert list(result["attrition_rate"]) == [100.0, 100.0, 0.0, 0.0]


def test_satisfaction_rate_is_share_of_each_group_that_left():
    # Guards against dividing by total company leavers instead of group size.
    # Score 1: 2 of 2 left (100%). Score 4: 1 of 4 left (25%).
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 4, 4, 4, 4],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0
    assert result.loc[4, "attrition_rate"] == 25.0


def test_satisfaction_summary_is_sorted_by_score():
    df = make_employees().sample(frac=1, random_state=0)  # shuffle rows
    result = satisfaction_summary(df)
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Safety checks that apply to every metric
# ---------------------------------------------------------------------------

def test_metrics_do_not_change_the_input_data():
    df = make_employees()
    original = df.copy()

    attrition_rate(df)
    attrition_by_department(df)
    attrition_by_overtime(df)
    average_income_by_attrition(df)
    satisfaction_summary(df)

    pd.testing.assert_frame_equal(df, original)
