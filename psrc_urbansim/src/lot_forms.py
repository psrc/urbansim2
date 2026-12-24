"""
Proposals for zoning that is defined in units per lot (e.g. HB 1110).

The units_per_lot development templates define the number of units and the unit size.
They are matched to parcels using the units_per_lot development constraints, as in Opus
(create_from_parcel_and_development_template). The resulting proposals are evaluated by
PSRCSqFtProForma.lookup_lots() and compete with proposals of all other forms.
"""
import numpy as np
import pandas as pd
import orca

UNITS_PER_LOT = "units_per_lot"
UNITS_PER_ACRE = "units_per_acre"
HEIGHT_PER_STORY = 12.0

# generic land use type of the template -> form in forms.csv
LOT_FORMS = {1: "sfr_lot", 2: "mfr_lot"}
RESIDENTIAL_LAND_USES = {1: "single_family_residential", 2: "multi_family_residential"}


def get_lot_templates(templates, components, land_use_types):
    """Active units_per_lot templates with number of units, building sqft and form."""
    df = templates[(templates.density_type == UNITS_PER_LOT) & (templates.is_active == 1)]
    comp = components[components.template_id.isin(df.index)].set_index("template_id")
    if comp.index.duplicated().any() or not df.index.isin(comp.index).all():
        raise ValueError("Each units_per_lot template must have exactly one component.")
    res = pd.DataFrame({
        "units": df.density.astype("float64"),
        "building_sqft": df.density.astype("float64") * comp.building_sqft_per_unit.reindex(df.index),
        "land_sqft_min": df.land_sqft_min,
        "land_sqft_max": df.land_sqft_max,
        "generic_land_use_type_id": land_use_types.generic_land_use_type_id.reindex(df.land_use_type_id).values,
        }, index=df.index)
    res["form"] = res.generic_land_use_type_id.map(LOT_FORMS)
    if res.form.isna().any():
        raise ValueError("The units_per_lot templates must be single-family or multi-family.")
    return res.rename_axis("template_id").reset_index()


def match_lots(lot_templates, constraints, parcels):
    """
    Combine parcels and units_per_lot templates that are allowed by the constraints, i.e. the
    number of units is within the minimum and maximum for the land use, the parcel size is within
    the range of the template and the building fits into max_height and max_coverage.

    parcels must have columns plan_type_id, parcel_sqft, max_height and max_coverage.
    Returns one row per parcel and template.
    """
    constr = constraints[constraints.constraint_type == UNITS_PER_LOT]
    allowed = pd.merge(constr[["plan_type_id", "generic_land_use_type_id", "minimum", "maximum"]],
                       lot_templates, on="generic_land_use_type_id")
    # -1 means not constrained
    allowed["fits"] = (allowed.units >= allowed.minimum) & ((allowed.units <= allowed.maximum) | (allowed.maximum == -1))
    # if there are multiple constraints for the same land use, all of them must be met
    allowed = allowed[allowed.groupby(["plan_type_id", "template_id"]).fits.transform("all")]
    allowed = allowed.drop_duplicates(["plan_type_id", "template_id"])

    pcl = parcels[["plan_type_id", "parcel_sqft", "max_height", "max_coverage"]].rename_axis("parcel_id").reset_index()
    res = pd.merge(pcl, allowed, on="plan_type_id")
    res = res[(res.parcel_sqft >= res.land_sqft_min) & (res.parcel_sqft <= res.land_sqft_max)]
    # the footprint is limited by coverage
    res = res[res.building_sqft <= res.parcel_sqft * res.max_coverage * res.max_height / HEIGHT_PER_STORY]
    return res[["parcel_id", "template_id", "form", "units", "building_sqft"]].reset_index(drop=True)


def get_per_lot_only_uses(constraints):
    """
    Plan types (index) that allow single-family or multi-family (columns) per lot but not per acre.
    zoning_heights has only one max_du per plan type, which for these uses belongs to another land use.
    """
    allowed = constraints[constraints.maximum != 0]
    res = pd.DataFrame(index=pd.Index(constraints.plan_type_id.unique(), name="plan_type_id"))
    for glu, name in RESIDENTIAL_LAND_USES.items():
        this_use = allowed[allowed.generic_land_use_type_id == glu]
        per_lot = this_use.plan_type_id[this_use.constraint_type == UNITS_PER_LOT]
        per_acre = this_use.plan_type_id[this_use.constraint_type == UNITS_PER_ACRE]
        res[name] = res.index.isin(per_lot) & ~res.index.isin(per_acre)
    return res


@orca.table('per_lot_only_uses', cache=True)
def per_lot_only_uses(development_constraints):
    return get_per_lot_only_uses(development_constraints.local)


@orca.table('lot_candidates', cache=True)
def lot_candidates(parcels, development_constraints, development_templates, development_template_components, land_use_types):
    templates = get_lot_templates(development_templates.local, development_template_components.local, land_use_types.local)
    return match_lots(templates, development_constraints.local,
                      parcels.to_frame(["plan_type_id", "parcel_sqft", "max_height", "max_coverage"]))


@orca.table('lot_proposals', cache=True, cache_scope='step')
def lot_proposals(lot_candidates, parcels):
    # Existing buildings are always replaced, so propose only projects that add units.
    df = lot_candidates.local
    return df[df.units.values > parcels.residential_units.reindex(df.parcel_id).values]
