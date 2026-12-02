import pandas as pd
import pytest

from src.load_data import REQUIRED_COLUMNS, clean_employee_data, load_employee_data


def make_row(**overrides):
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


def test_missing_required_column_raises_clear_error():
    df = pd.DataFrame([make_row()]).drop(columns=["overtime"])
    with pytest.raises(ValueError, match="overtime"):
        clean_employee_data(df)


def test_missing_values_get_documented_defaults():
    df = pd.DataFrame(
        [
            make_row(employee_id=1, monthly_income=4000),
            make_row(employee_id=2, monthly_income=6000),
            make_row(
                employee_id=3,
                department=None,
                overtime=None,
                travel_frequency=None,
                job_satisfaction=None,
                monthly_income=None,
            ),
        ]
    )
    row = clean_employee_data(df).iloc[2]
    assert row["department"] == "Unknown"
    assert row["overtime"] == "No"
    assert row["travel_frequency"] == "Rarely"
    assert row["job_satisfaction"] == 3
    assert row["monthly_income"] == 5000  # median of 4000 and 6000


def test_text_columns_are_trimmed_and_attrition_is_normalised():
    df = pd.DataFrame([make_row(department="  Sales ", overtime=" Yes", attrition=" yes ")])
    row = clean_employee_data(df).iloc[0]
    assert row["department"] == "Sales"
    assert row["overtime"] == "Yes"
    assert row["attrition"] == "Yes"


def test_cleaning_does_not_modify_the_original_dataframe():
    df = pd.DataFrame([make_row(department="  Sales ")])
    clean_employee_data(df)
    assert df.loc[0, "department"] == "  Sales "


# ---------- real data file ----------

def test_employee_csv_has_all_required_columns_and_unique_ids():
    df = load_employee_data("data/employees.csv")
    assert set(REQUIRED_COLUMNS) <= set(df.columns)
    assert df["employee_id"].is_unique


def test_employee_csv_attrition_values_are_only_yes_or_no():
    df = clean_employee_data(load_employee_data("data/employees.csv"))
    assert set(df["attrition"].unique()) <= {"Yes", "No"}
