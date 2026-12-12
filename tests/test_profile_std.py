import json

import pandas as pd
import pytest

from table_agent.utils.data_profiling import profile_multiple_csvs, simple_data_profile


def test_single_row_csv_writes_null_std(tmp_path):
    source = tmp_path / "sales.csv"
    source.write_text("amount\n42\n", encoding="utf-8")

    profiles = profile_multiple_csvs([source], tmp_path)

    output = tmp_path / "default_data_profiling.json"
    saved = json.loads(output.read_text(encoding="utf-8"), parse_constant=pytest.fail)
    assert saved == profiles
    assert saved["sales.csv"]["columns"]["amount"]["stats"] == {
        "mean": 42.0,
        "std": None,
        "min": 42.0,
        "max": 42.0,
    }


@pytest.mark.parametrize("dtype", ["float64", "Int64", "Float64"])
@pytest.mark.parametrize(
    "values, expected",
    [
        ([None, None], None),
        ([None, 42], None),
        ([1, None, 3], pytest.approx(2**0.5)),
        ([2, 2], 0.0),
    ],
)
def test_std_uses_non_null_count(dtype, values, expected):
    df = pd.DataFrame({"amount": values}, dtype=dtype)

    stats = simple_data_profile(df)["columns"]["amount"]["stats"]

    assert stats["std"] == expected
