import pandas as pd
import pytest

from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)


# ---------- attrition_rate ----------

def test_attrition_rate_overall(sample_df):
    assert attrition_rate(sample_df) == 37.5  # 3 of 8 left


def test_attrition_rate_when_nobody_left(sample_df):
    sample_df["attrition"] = "No"
    assert attrition_rate(sample_df) == 0.0


def test_attrition_rate_when_everybody_left(sample_df):
    sample_df["attrition"] = "Yes"
    assert attrition_rate(sample_df) == 100.0


def test_attrition_rate_is_rounded_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


@pytest.mark.xfail(
    raises=ZeroDivisionError,
    strict=True,
    reason="Known issue: attrition_rate crashes on an empty dataset",
)
def test_attrition_rate_on_empty_data_does_not_crash(sample_df):
    assert attrition_rate(sample_df.iloc[0:0]) == 0.0


# ---------- attrition_by_department ----------

def test_attrition_by_department_values(sample_df):
    result = attrition_by_department(sample_df).set_index("department")
    assert result.loc["Sales", ["employees", "leavers", "attrition_rate"]].tolist() == [3, 2, 66.67]
    assert result.loc["HR", ["employees", "leavers", "attrition_rate"]].tolist() == [3, 1, 33.33]
    assert result.loc["IT", ["employees", "leavers", "attrition_rate"]].tolist() == [2, 0, 0.0]


def test_attrition_by_department_is_sorted_highest_rate_first(sample_df):
    result = attrition_by_department(sample_df)
    assert result["department"].tolist() == ["Sales", "HR", "IT"]


def test_attrition_by_department_accounts_for_every_employee(sample_df):
    result = attrition_by_department(sample_df)
    assert result["employees"].sum() == len(sample_df)
    assert result["leavers"].sum() == (sample_df["attrition"] == "Yes").sum()


def test_attrition_by_department_has_expected_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


# ---------- attrition_by_overtime ----------

def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df).set_index("overtime")
    assert result.loc["Yes", ["employees", "leavers", "attrition_rate"]].tolist() == [4, 3, 75.0]
    assert result.loc["No", ["employees", "leavers", "attrition_rate"]].tolist() == [4, 0, 0.0]


def test_attrition_by_overtime_accounts_for_every_employee(sample_df):
    result = attrition_by_overtime(sample_df)
    assert result["employees"].sum() == len(sample_df)


# ---------- average_income_by_attrition ----------

def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 4000.0  # (4000 + 5000 + 3000) / 3
    assert result.loc["No", "avg_monthly_income"] == 6000.0  # (6000+7000+5000+8000+4000) / 5


def test_average_income_by_attrition_has_expected_columns(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


# ---------- satisfaction_summary ----------

def test_satisfaction_summary_values(sample_df):
    result = satisfaction_summary(sample_df).set_index("job_satisfaction")
    cols = ["total_employees", "leavers", "attrition_rate"]
    assert result.loc[1, cols].tolist() == [1, 1, 100.0]
    assert result.loc[2, cols].tolist() == [3, 2, 66.67]
    assert result.loc[3, cols].tolist() == [2, 0, 0.0]
    assert result.loc[4, cols].tolist() == [2, 0, 0.0]


def test_satisfaction_rate_is_share_of_each_group_who_left():
    # Regression test: the rate once divided by ALL leavers instead of the group size.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5],
            "job_satisfaction": [1, 1, 2, 2, 2],
            "attrition": ["Yes", "Yes", "Yes", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 100.0  # both employees left
    assert result.loc[2, "attrition_rate"] == 33.33  # 1 of 3 left


def test_satisfaction_summary_is_sorted_by_score(sample_df):
    result = satisfaction_summary(sample_df.sample(frac=1, random_state=0))
    assert result["job_satisfaction"].tolist() == [1, 2, 3, 4]


def test_satisfaction_rates_never_exceed_100(sample_df):
    assert (satisfaction_summary(sample_df)["attrition_rate"] <= 100).all()
