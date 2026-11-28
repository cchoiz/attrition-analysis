import pandas as pd
from src.metrics import attrition_rate, attrition_by_department, satisfaction_summary


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_rate_on_empty_data_returns_zero():
    df = pd.DataFrame({"employee_id": [], "department": [], "attrition": []})
    assert attrition_rate(df) == 0.0


def test_satisfaction_rate_is_share_of_each_group_that_left():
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
