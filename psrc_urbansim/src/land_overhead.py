"""
Land overhead: the share of a parcel that is not available for buildings
(new streets, stormwater, open space). Zoned densities (units per acre, FAR) apply
to the whole lot, so they are reduced by this overhead and not by lot coverage.
Lot coverage only limits the building footprint, i.e. the height limit.

The rates are defined in the land_overhead section of proforma.yaml. They are
a simplification of percent_land_overhead in the Opus development templates.
"""
import numpy as np
import orca
import yaml
from psrc_urbansim.src.utils import get_yaml_spec_path


@orca.injectable('land_overhead_rates', cache=True)
def land_overhead_rates():
    with open(get_yaml_spec_path("proforma.yaml")) as f:
        return yaml.safe_load(f)["land_overhead"]


def overhead_share(rates, use, df):
    """
    Share of land (0-1) lost to overhead for the given use (building type name).

    rates : dict
        The land_overhead section of proforma.yaml. Each use has an attribute ("by")
        and a list of brackets, of which the first matching one applies. A bracket ends
        either "below" (exclusive) or "upto" (inclusive) a value of the attribute.
        The last bracket has no end.
    df : DataFrame
        Must contain the attribute that the rates of this use depend on.
    """
    use_rates = rates[use]
    # zoning attributes are float32, so round to get exact comparisons
    values = np.round(np.asarray(df[use_rates["by"]], dtype="float64"), 4)
    brackets = use_rates["brackets"]
    conditions = []
    for bracket in brackets[:-1]:
        if "below" in bracket:
            conditions.append(values < bracket["below"])
        else:
            conditions.append(values <= bracket["upto"])
    percents = [bracket["percent"] for bracket in brackets]
    if len(brackets) == 1: # flat rate
        return np.full(len(values), percents[0] / 100.0)
    return np.select(conditions, percents[:-1], default=percents[-1]) / 100.0


def net_land_share(rates, use_shares, df):
    """
    Share of land (0-1) available for buildings, averaged over uses.

    use_shares : dict
        Uses and their (not necessarily normalized) shares of the building sqft.
    """
    total = float(sum(use_shares.values()))
    overhead = sum(share / total * overhead_share(rates, use, df)
                   for use, share in use_shares.items() if share > 0)
    return 1 - overhead
