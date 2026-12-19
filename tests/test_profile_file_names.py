import json

import pytest

from table_agent.utils.data_profiling import profile_multiple_csvs


@pytest.mark.parametrize("missing", [False, True])
def test_same_name_tables_keep_separate_profiles(tmp_path, missing):
    first = tmp_path / "east" / "sales.csv"
    second = tmp_path / "west" / "sales.csv"
    other = tmp_path / "stores.csv"
    output = tmp_path / "profiles.json"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text("item\npen\nbook\n", encoding="utf-8")
    if not missing:
        second.write_text("item\npaper\n", encoding="utf-8")
    other.write_text("city\nParis\n", encoding="utf-8")

    profiles = profile_multiple_csvs([str(first), str(second), str(other)], str(output))

    assert set(profiles) == {str(first), str(second), other.name}
    assert profiles[str(first)]["num_rows"] == 2
    assert profiles[str(first)]["filename"] == first.name
    if missing:
        assert "error" in profiles[str(second)]
        assert profiles[str(second)]["file_path"] == str(second)
    else:
        assert profiles[str(second)]["num_rows"] == 1
    assert profiles[other.name]["num_rows"] == 1
    assert json.loads(output.read_text(encoding="utf-8")) == profiles


def test_repeated_path_keeps_basename(tmp_path):
    table = tmp_path / "sales.csv"
    table.write_text("item\npen\n", encoding="utf-8")

    profiles = profile_multiple_csvs([str(table)] * 2, str(tmp_path / "profiles.json"))

    assert list(profiles) == [table.name]
