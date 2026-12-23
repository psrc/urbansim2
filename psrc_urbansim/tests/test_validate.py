import numpy as np
import pandas as pd
import pytest

from psrc_urbansim.validate import compare as cmp
from psrc_urbansim.validate.fingerprint import diff_hashes, hash_store, hash_table
from psrc_urbansim.validate.summary import summarize_year


def summary(zone_values, measure="jobs"):
    rows = [(2024, "zone", i, measure, v) for i, v in enumerate(zone_values)]
    rows.append((2024, "region", 0, measure, sum(zone_values)))
    return pd.DataFrame(rows, columns=["year", "geography", "id", "measure", "value"])


def get(result, geography, column):
    return result.set_index("geography").loc[geography, column]


def test_hash_ignores_column_order_but_not_values_or_row_order():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", None]}, index=pd.Index([5, 6], name="id"))
    assert hash_table(df) == hash_table(df[["b", "a"]])
    assert hash_table(df)["a"] != hash_table(df.assign(a=[1, 3]))["a"]
    assert hash_table(df) != hash_table(df.iloc[::-1])


def test_diff_hashes_names_the_changed_table_and_column(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    df.to_hdf(tmp_path / "old.h5", key="parcels")
    df.to_hdf(tmp_path / "old.h5", key="zones")
    df.assign(b=[3.0, 5.0]).to_hdf(tmp_path / "new.h5", key="parcels")
    df.to_hdf(tmp_path / "new.h5", key="zones")
    old, new = hash_store(tmp_path / "old.h5"), hash_store(tmp_path / "new.h5")
    assert diff_hashes(old, new) == ["parcels: b"]
    assert diff_hashes(old, old) == []


def test_moving_jobs_between_zones_shows_in_zones_but_not_region():
    result = cmp.compare_statistical([summary([500, 500])], [summary([400, 600])])
    assert get(result, "zone", "difference") == pytest.approx(0.1)
    assert not get(result, "zone", "ok")
    assert get(result, "region", "difference") == 0
    assert get(result, "region", "ok")


def test_tolerance_follows_the_variation_between_reference_seeds():
    reference = [summary([500, 500]), summary([400, 600])]  # seeds differ by 10%
    result = cmp.compare_statistical(reference, [summary([420, 580])])
    assert get(result, "zone", "tolerance") == pytest.approx(0.15)
    assert get(result, "zone", "ok")
    result = cmp.compare_statistical(reference, [summary([100, 900])])
    assert not get(result, "zone", "ok")


def test_regional_total_change_and_missing_measure_fail():
    result = cmp.compare_statistical([summary([500, 500])], [summary([510, 510])])
    assert not get(result, "region", "ok")
    result = cmp.compare_statistical([summary([500, 500])], [summary([500, 500], "other")])
    assert not result.ok.any()


def test_refuses_runs_on_different_inputs():
    old = {"years": [2024, 2025], "inputs": {"jobs": {"sector_id": "1"}}}
    new = {"years": [2024, 2025], "inputs": {"jobs": {"sector_id": "2"}}}
    with pytest.raises(cmp.NotComparable, match="jobs: sector_id"):
        cmp.check_comparable(old, new)
    assert cmp.check_comparable(old, new, allow_different_inputs=True) == ["jobs: sector_id"]


def test_summary_places_agents_and_counts_unplaced():
    tables = {
        "parcels": pd.DataFrame({"county_id": [33, 53], "city_id": [1, 2], "zone_id": [10, 20],
                                 "land_value": [100.0, np.nan]}, index=[1, 2]),
        "buildings": pd.DataFrame({"parcel_id": [1, 2], "residential_units": [3, 0],
                                   "non_residential_sqft": [0, 900]}, index=[11, 12]),
        "households": pd.DataFrame({"building_id": [11, 11, -1], "income": [5, 6, 7]}, index=[1, 2, 3]),
        "jobs": pd.DataFrame({"building_id": [12, 12], "sector_id": [7, 9]}, index=[1, 2]),
        "persons": pd.DataFrame({"household_id": [1, 3], "job_id": [1, -1], "work_at_home": [0, 1]}),
    }
    s = summarize_year(tables).set_index(["geography", "id", "measure"]).value
    assert s["region", 0, "households"] == 3
    assert s["zone", 10, "households"] == 2
    assert s["zone", -1, "households"] == 1
    assert s["region", 0, "unplaced_households"] == 1
    assert s["county", 53, "jobs"] == 2
    assert s["county", 53, "jobs_sector_7"] == 1
    assert s["region", 0, "land_value"] == 100
    assert s["city", 1, "persons_with_job"] == 1
