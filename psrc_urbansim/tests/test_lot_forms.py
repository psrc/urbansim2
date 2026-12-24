import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import orca

CONFIGS = Path(__file__).parents[2] / "configs"
SF, MF = "single_family_residential", "multi_family_residential"


@pytest.fixture(scope="module", autouse=True)
def model_code():
    # Other test modules rely on importing the variables for the first time,
    # so forget the model code afterwards (see also test_land_overhead.py).
    global lot_forms, sqftproforma, developer_models, models, variables_parcels
    before = set(sys.modules)
    lot_forms = importlib.import_module("psrc_urbansim.src.lot_forms")
    sqftproforma = importlib.import_module("psrc_urbansim.src.sqftproforma")
    developer_models = importlib.import_module("psrc_urbansim.src.developer_models")
    models = importlib.import_module("psrc_urbansim.src.models")
    variables_parcels = importlib.import_module("psrc_urbansim.vars.variables_parcels")
    yield
    orca.clear_all()
    for name in set(sys.modules) - before:
        if name.startswith("psrc_urbansim"):
            del sys.modules[name]


@pytest.fixture
def templates():
    # template_id: units, unit size, land range, land use type (24 = SF, 14 = MF)
    data = {1: (6., 1000., 0, 1e6, 24, "units_per_acre", 1),
            301: (2., 1400., 3000, 50000, 24, "units_per_lot", 1),
            302: (3., 1100., 3000, 50000, 14, "units_per_lot", 1),
            303: (4., 900., 3000, 50000, 14, "units_per_lot", 1),
            305: (6., 700., 3000, 50000, 14, "units_per_lot", 1),
            307: (8., 650., 5000, 50000, 14, "units_per_lot", 1),
            399: (4., 900., 3000, 50000, 14, "units_per_lot", 0)}
    df = pd.DataFrame.from_dict(data, orient="index", columns=["density", "size", "land_sqft_min", "land_sqft_max",
                                                               "land_use_type_id", "density_type", "is_active"])
    comp = pd.DataFrame({"template_id": df.index, "building_sqft_per_unit": df["size"].values})
    lut = pd.DataFrame({"generic_land_use_type_id": [1, 2]}, index=[24, 14])
    return lot_forms.get_lot_templates(df.drop(columns="size"), comp, lut)


def constraints(*rows):
    return pd.DataFrame(rows, columns=["plan_type_id", "generic_land_use_type_id", "constraint_type", "minimum", "maximum"])


def parcels(**kwargs):
    return pd.DataFrame({**dict(plan_type_id=[1], parcel_sqft=[7800.], max_height=[35.], max_coverage=[0.5]), **kwargs})


def test_only_active_per_lot_templates(templates):
    assert templates.template_id.tolist() == [301, 302, 303, 305, 307]
    assert templates.form.tolist() == ["sfr_lot"] + 4 * ["mfr_lot"]
    assert templates.building_sqft.tolist() == [2800, 3300, 3600, 4200, 5200]


@pytest.mark.parametrize("minimum, maximum, expected", [
    (3, 4, [302, 303]), (0, 4, [302, 303]), (4, 6, [303, 305]), (0, 2, []), (3, 8, [302, 303, 305, 307]),
    (4, -1, [303, 305, 307])])
def test_minimum_and_maximum(templates, minimum, maximum, expected):
    res = lot_forms.match_lots(templates, constraints((1, 2, "units_per_lot", minimum, maximum)), parcels())
    assert res.template_id.tolist() == expected


def test_land_use_and_constraint_type_must_match(templates):
    constr = constraints((1, 1, "units_per_lot", 1, 4), (1, 2, "units_per_acre", 1, 4), (2, 2, "units_per_lot", 1, 4))
    assert lot_forms.match_lots(templates, constr, parcels()).template_id.tolist() == [301]


def test_all_constraints_must_be_met(templates):
    constr = constraints((1, 2, "units_per_lot", 1, 4), (1, 2, "units_per_lot", 4, 8))
    assert lot_forms.match_lots(templates, constr, parcels()).template_id.tolist() == [303]


@pytest.mark.parametrize("sqft, expected", [(2999, []), (3000, [303]), (50000, [303]), (50001, [])])
def test_lot_size(templates, sqft, expected):
    pcl = parcels(parcel_sqft=[sqft], max_coverage=[1.])
    res = lot_forms.match_lots(templates, constraints((1, 2, "units_per_lot", 4, 4)), pcl)
    assert res.template_id.tolist() == expected


@pytest.mark.parametrize("coverage, expected", [(0.25, [303]), (0.24, [])]) # 7200 sqft x 24 ft / 12 x 0.25 = 3600
def test_building_must_fit_height_and_coverage(templates, coverage, expected):
    pcl = parcels(parcel_sqft=[7200.], max_height=[24.], max_coverage=[coverage])
    res = lot_forms.match_lots(templates, constraints((1, 2, "units_per_lot", 4, 4)), pcl)
    assert res.template_id.tolist() == expected


def test_proposals_must_add_units():
    cand = pd.DataFrame({"parcel_id": [1, 1, 2, 3], "units": [3., 4., 4., 4.]})
    pcl = pd.DataFrame({"residential_units": [3, 4, 0]}, index=[1, 2, 3])
    res = lot_forms.lot_proposals(orca.DataFrameWrapper("lot_candidates", cand), pcl)
    assert list(zip(res.parcel_id, res.units)) == [(1, 4), (3, 4)]


@pytest.fixture
def per_lot_only():
    return lot_forms.get_per_lot_only_uses(constraints(
        (1, 1, "units_per_acre", 0, 6), (1, 2, "units_per_lot", 3, 4),                                 # MF only per lot
        (2, 2, "units_per_acre", 0, 20), (2, 2, "units_per_lot", 3, 4),                                # MF both
        (3, 1, "units_per_acre", 0, 6), (3, 2, "units_per_lot", 3, 4), (3, 6, "units_per_acre", 0, 6), # mixed use as well
        (4, 2, "units_per_acre", 0, 0), (4, 2, "units_per_lot", 3, 4)))                                # lockout per acre


def test_per_lot_only_uses(per_lot_only):
    assert per_lot_only[MF].to_dict() == {1: True, 2: False, 3: True, 4: True}
    assert not per_lot_only[SF].any()


def test_per_acre_forms_are_blocked_for_per_lot_only_uses(per_lot_only):
    zoning = pd.DataFrame({"plan_type_id": [1, 2, 3], SF: [1, 0, 1], MF: 1, "mixed_use": [0, 0, 1]}, index=[10, 20, 30])
    orca.add_table("parcel_zoning", zoning)
    orca.add_table("per_lot_only_uses", per_lot_only)
    orca.add_injectable("pf_config", SimpleNamespace(
        form_glut={"mfr_apartment": [MF, "mixed_use"], "sfr": [SF], "mfr_lot": [MF]},
        form_density_type={"mfr_apartment": "units_per_acre", "sfr": "units_per_acre", "mfr_lot": "units_per_lot"}))
    def allowed(form):
        return sqftproforma.parcel_is_allowed_func(form)[form].tolist()
    assert allowed("mfr_apartment") == [False, True, True]
    assert allowed("sfr") == [True, False, True]
    assert allowed("mfr_lot") == [True, True, True]


@pytest.fixture
def pf():
    res = sqftproforma.PSRCSqFtProForma.from_yaml(str_or_buffer=str(CONFIGS / "proforma.yaml"))
    n = len(res.uses)
    res.uses = np.array(res.uses)
    res.forms = {"mfr_lot": (res.uses == MF).astype("float64")}
    res.res_ratios = {"mfr_lot": 1.0}
    return res


def lot_sites(pf, **kwargs):
    return pd.DataFrame({**dict(parcel_size=[7200., 10000.], land_cost=[300000., 100000.], max_height=35.),
                         **{use: 400. for use in pf.uses}, **kwargs}, index=pd.Index([10, 20], name="parcel_id"))


LOTS = pd.DataFrame({"parcel_id": [10, 10, 20, 99], "template_id": [302, 303, 303, 303], "form": "mfr_lot",
                     "units": [3., 4., 4., 4.], "building_sqft": [3300., 3600., 3600., 3600.]})


def test_lookup_lots(pf):
    res = pf.lookup_lots("mfr_lot", lot_sites(pf), LOTS)
    assert res.index.tolist() == [10, 10, 20]
    assert res.lot_units.tolist() == [3, 4, 4]
    assert res.residential_sqft.tolist() == [3300, 3600, 3600]
    assert res.non_residential_sqft.tolist() == [0, 0, 0]
    np.testing.assert_allclose(res.max_profit_far, [3300 / 7200, 0.5, 0.36])
    np.testing.assert_allclose(res.building_revenue, res.building_sqft * 400)
    np.testing.assert_allclose(res.max_profit, res.building_revenue - res.total_cost)
    # same project on cheaper land
    assert res.total_cost.iloc[1] > res.total_cost.iloc[2]


def test_lookup_lots_costs_match_other_forms(pf):
    # FAR 0.5 is in the list of FARs, so the standard lookup gives the costs of the same building
    pf.fars = np.array(pf.fars)
    sites = lot_sites(pf, max_far=np.nan, max_dua=1000., ave_unit_size=900., max_coverage=0.2)
    pf.land_overhead = {MF: {"by": "max_dua", "brackets": [{"percent": 0}]}}
    pf.residential_uses = pd.Series(np.isin(pf.uses, [SF, MF]))
    pf.reference_dict = sqftproforma.sqftproforma.SqFtProFormaReference(**pf.__dict__).reference_dict
    std = pf._lookup_parking_cfg("mfr_lot", "surface", sites, None, None, None, None)
    std = std[(std.index == 10) & np.isclose(std.max_profit_far, 0.5)]
    lot = pf.lookup_lots("mfr_lot", sites, LOTS).iloc[[1]]
    assert len(std) == 1
    cols = ["building_sqft", "building_cost", "total_cost", "building_revenue", "max_profit", "financing_cost",
            "stories", "construction_time", "residential_sqft"]
    np.testing.assert_allclose(lot[cols].values.astype(float), std[cols].values.astype(float))


def test_lookup_lots_height_and_no_match(pf):
    assert len(pf.lookup_lots("mfr_lot", lot_sites(pf, max_height=11.), LOTS)) == 0
    assert len(pf.lookup_lots("mfr_lot", lot_sites(pf), LOTS[LOTS.parcel_id == 99])) == 0


def test_developer_uses_exact_units():
    # 3600 sqft with average unit size of 1300 would be 2.8 units
    btypes = pd.DataFrame({"name": [SF, MF, "commercial"], "is_residential": [1, 1, 0]}, index=[19, 12, 3])
    bt = pd.DataFrame({"feasibility_id": [1, 2], "lot_units": [4, 0], SF: 0., MF: [3600., 3900.], "commercial": 0.},
                      index=pd.Index([10, 20], name="parcel_id"))
    feas = pd.DataFrame({"feasibility_id": [1, 2], "parcel_id": [10, 20]}, index=pd.Index([10, 20], name="index"))
    ave = pd.Series(1300., index=[10, 20])
    dev = SimpleNamespace(feasibility_bt=bt, feasibility=feas, building_types=btypes,
                          ave_unit_size={SF: ave, MF: ave}, bldg_sqft_per_job=pd.Series(400., index=[10, 20]))
    developer_models.PSRCDeveloper._calculate_units_from_sqft(dev)
    assert dev.feasibility.residential_units.tolist() == [4, 3]
    assert dev.feasibility_bt_units[SF].tolist() == [0, 0]


def test_boost_does_not_apply_to_per_lot_buildings():
    orca.add_table("development_templates", pd.DataFrame({"density_type": ["far", "units_per_lot"]}, index=[5, 303]))
    orca.add_table("buildings", pd.DataFrame({"residential_units": [4, 4, 4], "template_id": [0, 303, 0],
                                              "year_built": [2030, 2030, 2000], "center": 1}, index=[1, 2, 3]))
    models.boost_density(orca.get_table("buildings"), "residential_units", 2030, 2023,
                         {"filter": "center", "boost_factor": 1.25})
    assert orca.get_table("buildings").residential_units.tolist() == [5, 4, 4]


def test_forms_file():
    forms = pd.read_csv(CONFIGS.parent / "data" / "forms.csv", index_col="form_name")
    lots = forms[forms.density_type == "units_per_lot"]
    assert set(lots.index) == set(lot_forms.LOT_FORMS.values())
    assert lots.loc["sfr_lot", SF] == 1 and lots.loc["mfr_lot", MF] == 1
    assert (lots.group == lots.index).all()
