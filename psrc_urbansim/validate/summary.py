"""Reduce a simulation output file to totals by year, geography and measure."""
import pandas as pd

GEOGRAPHIES = {"county": "county_id", "city": "city_id", "zone": "zone_id"}


def _ids(values, lookup):
    """Look up ids; agents without a valid location get -1."""
    return values.map(lookup).fillna(-1).astype("int64")


def summarize_year(tables):
    """Totals for one year. `tables` maps table name to DataFrame."""
    parcels, buildings = tables["parcels"], tables["buildings"]
    households, jobs, persons = tables["households"], tables["jobs"], tables["persons"]

    hh_parcel = _ids(households.building_id, buildings.parcel_id)
    job_parcel = _ids(jobs.building_id, buildings.parcel_id)
    person_parcel = _ids(persons.household_id, hh_parcel)

    # measure -> (parcel id of each record, value of each record)
    one = lambda df: pd.Series(1.0, index=df.index)
    measures = {
        "households": (hh_parcel, one(households)),
        "persons": (person_parcel, one(persons)),
        "household_income": (hh_parcel, households.income),
        "persons_with_job": (person_parcel, (persons.job_id > 0)),
        "work_at_home": (person_parcel, (persons.work_at_home > 0)),
        "jobs": (job_parcel, one(jobs)),
        "buildings": (buildings.parcel_id, one(buildings)),
        "residential_units": (buildings.parcel_id, buildings.residential_units),
        "non_residential_sqft": (buildings.parcel_id, buildings.non_residential_sqft),
        "land_value": (parcels.index.to_series(), parcels.land_value),
    }
    for sector in sorted(jobs.sector_id.unique()):
        measures[f"jobs_sector_{int(sector)}"] = (job_parcel, jobs.sector_id == sector)

    rows = []
    for measure, (parcel_id, value) in measures.items():
        value = value.astype("float64")
        rows.append(("region", 0, measure, value.sum()))
        for geo, column in GEOGRAPHIES.items():
            totals = value.groupby(_ids(parcel_id, parcels[column]).values).sum()
            rows.extend((geo, int(i), measure, v) for i, v in totals.items())
    rows.append(("region", 0, "unplaced_households", float((hh_parcel == -1).sum())))
    rows.append(("region", 0, "unplaced_jobs", float((job_parcel == -1).sum())))
    return pd.DataFrame(rows, columns=["geography", "id", "measure", "value"])


def summarize_results(path):
    """Summarize every simulated year in a results file."""
    frames = []
    with pd.HDFStore(path, mode="r") as store:
        years = sorted({k.split("/")[1] for k in store.keys()} - {"base"}, key=int)
        for year in years:
            names = ("parcels", "buildings", "households", "jobs", "persons")
            frame = summarize_year({n: store[f"{year}/{n}"] for n in names})
            frame.insert(0, "year", int(year))
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)
