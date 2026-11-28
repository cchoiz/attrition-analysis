import pandas as pd

# These functions expect data that has already gone through
# clean_employee_data(), so that leavers are marked exactly "Yes".


def attrition_rate(df: pd.DataFrame) -> float:
    if len(df) == 0:
        return 0.0
    leavers = df[df["attrition"] == "Yes"]
    return round((len(leavers) / len(df)) * 100, 2)


def attrition_by_department(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("department").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    grouped = grouped.reset_index()
    # Highest rate first; departments with the same rate are listed alphabetically.
    return grouped.sort_values(["attrition_rate", "department"], ascending=[False, True]).reset_index(drop=True)


def attrition_by_overtime(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("overtime").agg(
        employees=("attrition", "size"),
        leavers=("attrition", lambda s: (s == "Yes").sum()),
    )
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["employees"]) * 100, 2)
    return grouped.reset_index()


def average_income_by_attrition(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("attrition")["monthly_income"]
        .mean()
        .round(2)
        .reset_index(name="avg_monthly_income")
    )


def satisfaction_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby("job_satisfaction")
        .agg(total_employees=("attrition", "size"), leavers=("attrition", lambda s: (s == "Yes").sum()))
        .reset_index()
    )
    # Share of employees at each satisfaction level who left.
    grouped["attrition_rate"] = round((grouped["leavers"] / grouped["total_employees"]) * 100, 2)
    return grouped.sort_values("job_satisfaction")
