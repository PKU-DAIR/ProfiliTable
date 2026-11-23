import json
import numpy as np
import pandas as pd
import pytest

from table_agent.utils.data_profiling import profile_multiple_csvs, simple_data_profile


def test_simple_data_profile_handles_list_and_dict_columns():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "tags": [["a", "b"], ["c"], ["a", "b"], None],
            "meta": [
                {"k": 1, "n": 2},
                {"n": 2, "k": 1},
                {"k": 3},
                None,
            ],
        }
    )

    profile = simple_data_profile(df)

    assert profile["num_rows"] == 4
    assert profile["num_columns"] == 3

    tags_info = profile["columns"]["tags"]
    assert tags_info["non_null_count"] == 3
    assert tags_info["null_count"] == 1
    assert tags_info["unique_count"] == 2
    assert tags_info["top_values"] == {"['a', 'b']": 2, "['c']": 1}

    meta_info = profile["columns"]["meta"]
    assert meta_info["non_null_count"] == 3
    assert meta_info["null_count"] == 1
    assert meta_info["unique_count"] == 2
    assert sum(meta_info["top_values"].values()) == 3


def test_simple_data_profile_handles_mixed_nested_and_set_values():
    df = pd.DataFrame(
        {
            "mixed": [
                "['a']",
                ["a"],
                {"nested": [1, 2]},
                {"nested": [1, 2]},
                {"x", "y"},
                np.array([1, 2]),
                None,
            ]
        }
    )

    profile = simple_data_profile(df)
    mixed_info = profile["columns"]["mixed"]

    assert mixed_info["non_null_count"] == 6
    assert mixed_info["null_count"] == 1
    # "['a']" (str) and ["a"] (list) must be treated as distinct values
    assert mixed_info["unique_count"] == 5
    assert sum(mixed_info["top_values"].values()) == 6


def test_simple_data_profile_preserves_scalar_numeric_and_string_behavior():
    df = pd.DataFrame(
        {
            "score": [10.0, 20.0, None],
            "label": ["ok", "fail", "ok"],
        }
    )

    profile = simple_data_profile(df)

    assert profile["columns"]["score"]["non_null_count"] == 2
    assert profile["columns"]["score"]["null_count"] == 1
    assert profile["columns"]["score"]["unique_count"] == 2
    assert profile["columns"]["score"]["stats"] == {
        "mean": 15.0,
        "std": pytest.approx(np.std([10.0, 20.0], ddof=1)),
        "min": 10.0,
        "max": 20.0,
    }

    assert profile["columns"]["label"]["non_null_count"] == 3
    assert profile["columns"]["label"]["null_count"] == 0
    assert profile["columns"]["label"]["unique_count"] == 2
    assert profile["columns"]["label"]["top_values"] == {"ok": 2, "fail": 1}


def test_profile_multiple_csvs_jsonl_with_array_column(tmp_path):
    jsonl_path = tmp_path / "customers.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps({"set_id": "S001", "elements": ["g1", "g2"]}),
                json.dumps({"set_id": "S001", "elements": ["g1", "g2"]}),
                json.dumps({"set_id": "S002", "elements": ["g3"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "default_data_profiling.json"

    profiles = profile_multiple_csvs([str(jsonl_path)], str(out_json))

    assert "error" not in profiles["customers.jsonl"]
    assert profiles["customers.jsonl"]["num_rows"] == 3
    assert profiles["customers.jsonl"]["columns"]["elements"]["unique_count"] == 2
    assert profiles["customers.jsonl"]["columns"]["elements"]["top_values"] == {
        "['g1', 'g2']": 2,
        "['g3']": 1,
    }
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written == profiles


def test_simple_data_profile_handles_empty_and_all_null_columns():
    df = pd.DataFrame(
        {
            "empty_obj": pd.Series([], dtype="object"),
            "all_null": pd.Series([None, None], dtype="object"),
        }
    )

    profile = simple_data_profile(df)

    assert profile["num_rows"] == 2
    assert profile["columns"]["empty_obj"]["unique_count"] == 0
    assert profile["columns"]["empty_obj"]["top_values"] == {}
    assert profile["columns"]["all_null"]["null_count"] == 2
    assert profile["columns"]["all_null"]["unique_count"] == 0
    assert profile["columns"]["all_null"]["top_values"] == {}

