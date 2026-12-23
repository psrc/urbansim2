"""Cut a small, internally consistent base-year file for fast end-to-end tests."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def pick_zones(zones, share):
    """Whole FAZes, evenly spread by id, plus the zones flagged as Seattle/Bellevue CBD."""
    fazes = np.sort(zones.faz_id.unique())
    picked = fazes[::max(1, round(1 / share))]
    is_cbd = (zones.seattle_cbd == 1) | (zones.bellevue_cbd == 1)
    return zones.index[zones.faz_id.isin(picked) | is_cbd]


def subset_tables(tables, share):
    """Return a copy of `tables` restricted to a share of FAZes, with control totals scaled."""
    t = dict(tables)
    zones = pick_zones(t["zones"], share)
    t["zones"] = t["zones"].loc[zones]
    t["parcels"] = t["parcels"][t["parcels"].zone_id.isin(zones)]
    t["buildings"] = t["buildings"][t["buildings"].parcel_id.isin(t["parcels"].index)]
    in_area = lambda df: df[df.building_id.isin(t["buildings"].index)]
    t["households"] = in_area(t["households"])
    t["jobs"] = in_area(t["jobs"])

    persons = t["persons"][t["persons"].household_id.isin(t["households"].index)].copy()
    # Workers whose job is outside the area become workers without a job.
    persons.loc[(persons.job_id > 0) & ~persons.job_id.isin(t["jobs"].index), "job_id"] = -1
    t["persons"] = persons

    t["gridcells"] = t["gridcells"][t["gridcells"].index.isin(t["parcels"].grid_id)]
    t["schools"] = t["schools"][t["schools"].parcel_id.isin(t["parcels"].index)]
    for name in ("travel_data", "building_sqft_per_job"):
        keep = np.ones(len(t[name]), dtype=bool)
        for level in t[name].index.names:
            if "zone_id" in level:
                keep &= t[name].index.get_level_values(level).isin(zones)
        t[name] = t[name][keep]

    hh_controls, job_controls = "annual_household_control_totals", "annual_employment_control_totals"
    hh_share = len(t["households"]) / len(tables["households"])
    df = t[hh_controls]
    t[hh_controls] = df.assign(
        total_number_of_households=(df.total_number_of_households * hh_share).round())
    # By sector, because the area's industry mix can differ a lot from the region's.
    job_share = t["jobs"].sector_id.value_counts() / tables["jobs"].sector_id.value_counts()
    df = t[job_controls]
    t[job_controls] = df.assign(
        total_number_of_jobs=(df.total_number_of_jobs * df.sector_id.map(job_share).fillna(0)).round())
    return t


def create_subset(store, out_dir, share=0.05):
    """Write the subset and the csv files that the simulation reads from the data directory."""
    store, out_dir = Path(store), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with pd.HDFStore(store, mode="r") as source:
        tables = {k.lstrip("/"): source[k] for k in source.keys()}
    target = out_dir / f"subset_{store.name}"
    with pd.HDFStore(target, mode="w", complib="zlib", complevel=1) as out:
        for name, df in subset_tables(tables, share).items():
            out[name] = df
    for csv in store.parent.glob("*.csv"):
        shutil.copy2(csv, out_dir)
    return target
