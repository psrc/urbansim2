import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import orca
import yaml

CONFIG = Path(__file__).parents[2] / "configs" / "proforma.yaml"
SF, MF = "single_family_residential", "multi_family_residential"


@pytest.fixture(scope="module", autouse=True)
def model_code():
    # Other test modules call orca.clear_all() and then rely on importing the variables
    # for the first time, so import the model code here and forget it afterwards.
    global overhead_share, net_land_share, PSRCSqFtProForma, variables_parcels
    before = set(sys.modules)
    overhead = importlib.import_module("psrc_urbansim.src.land_overhead")
    overhead_share, net_land_share = overhead.overhead_share, overhead.net_land_share
    PSRCSqFtProForma = importlib.import_module("psrc_urbansim.src.sqftproforma").PSRCSqFtProForma
    variables_parcels = importlib.import_module("psrc_urbansim.vars.variables_parcels")
    yield
    for name in set(sys.modules) - before:
        if name.startswith("psrc_urbansim"):
            del sys.modules[name]


@pytest.fixture(scope="module")
def rates():
    return yaml.safe_load(CONFIG.read_text())["land_overhead"]


@pytest.mark.parametrize("use, attribute, values, percents", [
    (SF, "parcel_size", [1500, 5999, 6000, 50000], [5, 5, 30, 30]),
    (MF, "max_dua", [6, 23.9, 24, 60, 60.1], [20, 20, 15, 15, 10]),
    ("commercial", "max_far", [0.3, 1, 1.5, 3, 6, 6.9], [20, 20, 10, 10, 8, 5]),
    ("office", "max_far", [1, 3], [20, 10]),
    ("industrial", "max_far", [0.94, 0.95, 3], [25, 20, 20]),
    ("warehousing", "max_far", [0.94, 0.95], [25, 20]),
    ("tcu", "max_far", [0.94, 0.95], [25, 20]),
])
def test_overhead_brackets(rates, use, attribute, values, percents):
    # float32 as in the zoning table
    df = pd.DataFrame({attribute: np.array(values, dtype="float32")})
    np.testing.assert_allclose(overhead_share(rates, use, df) * 100, percents)


def test_flat_rate():
    rates = {SF: {"by": "parcel_size", "brackets": [{"percent": 30}]}}
    assert overhead_share(rates, SF, pd.DataFrame({"parcel_size": [1000., 9000.]})).tolist() == [0.3, 0.3]


def test_all_uses_have_rates(rates):
    assert set(yaml.safe_load(CONFIG.read_text())["uses"]) == set(rates)


def test_net_land_share_is_weighted_by_use(rates):
    df = pd.DataFrame({"max_far": [0.5]})
    # commercial 20%, industrial 25%; shares do not need to sum to 1
    np.testing.assert_allclose(net_land_share(rates, {"commercial": 0.3, "industrial": 0.1}, df), 1 - 0.2125)


def limits(rates, form, resratio, **zoning):
    uses = [SF, MF, "commercial"]
    pf = SimpleNamespace(uses=uses, residential_uses=pd.Series([1, 1, 0]), building_efficiency=1,
                         land_overhead=rates, forms={"form": np.array(form)})
    pf._net_land_share = lambda *args, **kwargs: PSRCSqFtProForma._net_land_share(pf, *args, **kwargs)
    df = pd.DataFrame({**dict(parcel_size=7800., max_dua=6., max_far=np.nan, ave_unit_size=2000.,
                              max_far_from_heights=3., max_coverage=0.5), **zoning}, index=[1])
    return PSRCSqFtProForma._min_max_fars(pf, df, resratio, "form").iloc[0]


def test_single_family_limit_uses_overhead_not_coverage(rates):
    units = limits(rates, [1., 0, 0], 1.) * 7800 / 2000
    assert units == pytest.approx(6 * 7800 / 43560 * 0.7)
    assert limits(rates, [1., 0, 0], 1., max_coverage=0.9) == pytest.approx(units * 2000 / 7800)


def test_far_limit_uses_overhead(rates):
    assert limits(rates, [0, 0, 1.], 0., max_far=1.2) == pytest.approx(1.2 * 0.9)


def test_height_times_coverage_is_the_cap(rates):
    assert limits(rates, [0, 0, 1.], 0., max_far=2.) == pytest.approx(3 * 0.5)
    # full coverage is not reduced
    assert limits(rates, [0, 0, 1.], 0., max_far=5., max_coverage=1.) == pytest.approx(3)


def test_mixed_form_uses_residential_and_nonresidential_rates(rates):
    res = 20 / 43560 * 2000 / 0.5 * 0.8  # MF below 24 units per acre: 20%
    result = limits(rates, [0, 0.5, 0.5], 0.5, max_dua=20., max_far=1.2)
    assert result == pytest.approx(0.5 * 1.2 * 0.9 + 0.5 * res)
    # without a FAR limit only the residential part counts
    assert limits(rates, [0, 0.5, 0.5], 0.5, max_dua=20.) == pytest.approx(min(res, 1.5))


def test_max_coverage_default_only_if_missing():
    parcels = pd.DataFrame({"plan_type_id": [1, 2, 3, 9]}, index=[10, 20, 30, 40])
    zoning = pd.DataFrame({"max_coverage": [1.0, 0.35, 0.0]}, index=[1, 2, 3])
    result = variables_parcels.max_coverage(parcels, zoning)
    np.testing.assert_allclose(result, [1.0, 0.35, 0.8, 0.8])


def test_screening_capacity(rates):
    parcels = pd.DataFrame({"parcel_sqft": [10000.] * 6}, index=range(1, 7))
    flags = dict(single_family_residential=0, multi_family_residential=0, mixed_use=0,
                 commercial=0, office=0, industrial=0, max_du=0., max_far=np.nan)
    zoning = pd.DataFrame([
        {**flags, "single_family_residential": 1, "max_du": 6.},
        {**flags, "single_family_residential": 1, "multi_family_residential": 1, "max_du": 6.}, # smaller overhead counts
        {**flags, "industrial": 1, "max_far": 0.5},
        {**flags, "single_family_residential": 1, "commercial": 1, "max_du": 6., "max_far": 2.}, # larger capacity counts
        flags,
        {**flags, "single_family_residential": 1, "multi_family_residential": 1, "max_du": 6.}], # MF only per lot
        index=parcels.index)
    zoning["plan_type_id"] = range(1, 7)
    per_lot_only = pd.DataFrame({SF: False, MF: [False, True]}, index=[1, 6])
    result = variables_parcels.screening_capacity(parcels, orca.DataFrameWrapper("parcel_zoning", zoning), rates, per_lot_only)
    res = 6 / 43560 * 1870 * 10000
    np.testing.assert_allclose(result, [res * 0.7, res * 0.8, 0.5 * 0.75 * 10000, 2 * 0.9 * 10000, 0, res * 0.7])
