"""Checks the full pipeline against the real employee file.

Expected numbers were verified by hand-counting data/employees.csv.
If the CSV changes, these values should change too.
"""
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture(scope="module")
def employees():
    return clean_employee_data(load_employee_data("data/employees.csv"))


def test_overall_attrition_rate(employees):
    assert len(employees) == 30
    assert attrition_rate(employees) == 43.33  # 13 of 30


def test_department_leavers_add_up_to_total(employees):
    assert attrition_by_department(employees)["leavers"].sum() == 13


def test_overtime_split(employees):
    result = attrition_by_overtime(employees).set_index("overtime")
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "attrition_rate"] == 0.0


def test_leavers_earn_less_on_average(employees):
    result = average_income_by_attrition(employees).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 4415.38
    assert result.loc["No", "avg_monthly_income"] == 6311.76


def test_satisfaction_rates_on_real_data(employees):
    result = satisfaction_summary(employees).set_index("job_satisfaction")
    assert result["attrition_rate"].to_dict() == {1: 100.0, 2: 100.0, 3: 0.0, 4: 0.0}
