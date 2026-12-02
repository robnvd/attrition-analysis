import pandas as pd
import pytest


@pytest.fixture
def sample_df():
    """Eight employees small enough to check every number by hand.

    Leavers: employees 1, 3 and 5 (3 of 8 = 37.5%).
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR", "IT", "IT"],
            "monthly_income": [4000, 6000, 5000, 7000, 3000, 5000, 8000, 4000],
            "job_satisfaction": [1, 3, 2, 4, 2, 3, 4, 2],
            "overtime": ["Yes", "No", "Yes", "No", "Yes", "No", "No", "Yes"],
            "attrition": ["Yes", "No", "Yes", "No", "Yes", "No", "No", "No"],
        }
    )
