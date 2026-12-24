import os
from pathlib import Path
import numpy as np
import pandas as pd
import orca
import logging
from developer import sqftproforma
from urbansim.utils import misc
from urbansim_defaults.utils import to_frame
from developer.utils import yaml_to_dict
from developer.utils import columnize
from psrc_urbansim.src.utils import get_yaml_spec_path, get_data_file_path
from psrc_urbansim.src.land_overhead import net_land_share
from psrc_urbansim.src.lot_forms import UNITS_PER_ACRE, UNITS_PER_LOT
# from urbansim_parcel import pipeline_utils as pl

#from urbansim_defaults.utils import apply_parcel_callbacks, lookup_by_form
logger = logging.getLogger(__name__)

@orca.injectable("uses_and_forms")
def uses_and_forms(building_types, #land_use_types, development_templates, development_template_components, generic_land_use_types
                      ):
    #formfile = os.path.join(misc.data_dir(), "forms.csv")
    formfile = get_data_file_path("forms.csv")
    forms = pd.read_csv(formfile)
    forms = forms.set_index("form_name")
    #uses =  pd.merge(development_template_components.local[["building_type_id", "template_id", "description", "percent_building_sqft"]],
    #                     development_templates.local[["land_use_type_id", "density_type"]], left_on="template_id", right_index=True, how="left")
    #uses.description.loc[np.core.defchararray.startswith(uses.description.values.astype("string"), "sfr")] = "sfr" # since there are 2 sfr uses (sfr_plat, sfr_parcel)
    # remove template_id in order to remove duplicates
    #blduses = uses.drop("template_id", 1).drop_duplicates()
    # add template_id back in order to group the components into forms
    #blduses[["template_id"]] = uses[["template_id"]] 
    # to make sure that all components of included templates are present (in case they were dropped)
    #blduses = uses[uses.template_id.isin(blduses.template_id.values)]
    blduses = building_types.local[["building_type_name", "is_residential"]]
    blduses = blduses.loc[blduses.building_type_name.isin(forms.columns), :]
    blduses["building_type_id"] = blduses.index
    #blduses = pd.merge(blduses, building_types.local[["building_type_name", "is_residential"]], left_on="building_type_id", right_index=True, how="left")
    #blduses = pd.merge(blduses, land_use_types.local[["land_use_name", "generic_land_use_type_id"]], left_on="land_use_type_id", right_index=True, how="left")
    #blduses = pd.merge(blduses, generic_land_use_types.local[["generic_land_use_type_name"]], how="left", on = "generic_land_use_type_id")
    # rename duplicated description
    #tmp = blduses[['template_id', 'description']].drop_duplicates()
    #is_dupl = tmp.duplicated('description')
    #if is_dupl.any():
        #dupltmp = tmp[is_dupl]
        #for desc in np.unique(dupltmp.description):
            #thisdescr = dupltmp[dupltmp.description == desc]
            #thisdescr.loc[:, "description"] = blduses['description'][thisdescr.index]+ np.arange(2,thisdescr.index.size+2).astype("str")
            #for templ in thisdescr.template_id.values:
                #blduses.loc[blduses.template_id == templ, 'description'] = thisdescr.loc[thisdescr.template_id == templ, "description"].values[0]
    return [blduses, forms]

# Empty function. Series indexed by parcel_id
@orca.injectable("parcel_price_placeholder", autocall=False)
def parcel_price_placeholder(use, **kwargs):
    return orca.get_table('parcels').land_value

# Return price per sqft for given use (building type). Series indexed by parcel_id
@orca.injectable("parcel_sales_price_func", autocall=False)
def parcel_sales_price_func(use, config):
    pcl = orca.get_table('parcels')
    # Temporarily use the expected sales price model coefficients
    isusecoef = config.price_coefs.building_type_name == use
    coef_const = config.price_coefs[np.logical_and(isusecoef, config.price_coefs.coefficient_name == "constant")].estimate
    coef_lvpsf = config.price_coefs[np.logical_and(isusecoef, config.price_coefs.coefficient_name == "lnclvalue_psf")].estimate
    values = coef_const.values + coef_lvpsf.values*np.log(pcl.land_value/pcl.parcel_sqft)
    if sum(isusecoef) > 2:
        coef_size = config.price_coefs[np.logical_and(isusecoef, config.price_coefs.coefficient_name == "lnpsqft")].estimate
        values = values + coef_size.values*np.log(pcl.parcel_sqft)
    #return np.exp(coef_const.values + coefvalue.values*np.log(pcl.land_value/pcl.parcel_sqft)).replace(np.inf, np.nan)
    #return np.exp(coef_const.values + coefvalue.values*np.log(pcl.land_value/pcl.parcel_sqft) + coefsize.values*np.log(pcl.parcel_sqft)).replace(np.inf, np.nan) 
    return np.exp(values).replace(np.inf, np.nan)
    #return values.replace(np.inf, np.nan).replace(-np.inf, np.nan)

@orca.injectable("parcel_is_allowed_func", autocall=False)
def parcel_is_allowed_func(form):
    config = orca.get_injectable("pf_config")
    glu = config.form_glut[form]
    zoning = orca.get_table('parcel_zoning').local
    res = pd.DataFrame({form: False}, index = zoning.index)
    for gt in glu:
        is_allowed = zoning[gt].values > 0
        if config.form_density_type[form] == UNITS_PER_ACRE:
            # exclude uses that are only allowed per lot, since max_dua belongs to another use
            per_lot_only = orca.get_table('per_lot_only_uses').local
            if gt in per_lot_only.columns:
                is_allowed = is_allowed & ~zoning.plan_type_id.isin(per_lot_only.index[per_lot_only[gt]]).values
        res[form] = res[form] | is_allowed
    return res

@orca.injectable("parcel_is_allowed_func_with_cap", autocall=False)
def parcel_is_allowed_func_with_cap(form):
    allowed = parcel_is_allowed_func(form)
    config = orca.get_injectable("pf_config")
    # cap development if amount built is sufficient
    pcl = orca.get_table("parcels")
    nrescap = orca.get_table("parcels")["cap_nonresidential_development"]
    rescap = orca.get_table("parcels")["cap_residential_development"]
    mixedcap = np.logical_and(nrescap, rescap)

    if config.res_ratios[form] < 1:
        if config.res_ratios[form] > 0: # mixed use
            allowed.loc[mixedcap[mixedcap == True].index] = False
        else: # non-res
            allowed.loc[nrescap[nrescap == True].index] = False
    else: # res
        allowed.loc[rescap[rescap == True].index] = False
    return allowed

@orca.injectable("set_ave_unit_size_func", autocall=False)
def set_ave_unit_size_func(pf, form, df):
    attrs = []
    #if pf.forms_df.ix[form, "condo_residential"] > 0:
    #    attrs = attrs + ["ave_unit_size_condo"]
    if pf.forms_df.loc[form, "multi_family_residential"] > 0:
        attrs = attrs + ["ave_unit_size_mf"]
    if pf.forms_df.loc[form, "single_family_residential"] > 0:
        attrs = attrs + ["ave_unit_size_sf"]
    if len(attrs) == 0:
        return df
    df["ave_unit_size"] = df[attrs].mean(axis = 1)
    return df
    
def update_sqftproforma(default_settings, yaml_file, proforma_uses, **kwargs):    
    # extract uses
    blduses = proforma_uses[0]
    forms_df = proforma_uses[1]
    #blduses = proforma_uses[["building_type_id", "building_type_name", "is_residential"]].drop_duplicates()
    # put uses into the same order as the config file
    blduses = pd.merge(pd.DataFrame({"uses":default_settings.uses}), blduses, left_on="uses", right_on="building_type_name")
    forms_df_extr = forms_df[blduses.uses]
    # store in a dictionary
    local_settings = {}
    local_settings["uses"] = blduses.uses.values
    local_settings["residential_uses"] = blduses.is_residential
    local_settings["residential_uses"].index = blduses.building_type_id
    # get coefficient file for modeling price
    #coeffile = os.path.join(misc.data_dir(), "expected_sales_unit_price_component_model_coefficients.csv")
    coeffile = Path(orca.get_injectable('settings')['data_dir']) / "total_value_psf_coefficients.csv"
    coefs = pd.read_csv(coeffile)
    #coefs = pd.merge(coefs, proforma_uses[['building_type_name', "building_type_id"]].drop_duplicates(), right_on="building_type_id", left_on="sub_model_id", how="left")
    coefs = pd.merge(coefs, blduses[['building_type_name', "building_type_id"]].drop_duplicates(), right_on="building_type_id", left_on="sub_model_id", how="left")
    local_settings["price_coefs"] = coefs
    
    #bsqft_coef = coefs[np.logical_and(coefs.coefficient_name == "lnbsqft", ~coefs.building_type_name.isna())][["estimate", "building_type_name"]]
    #local_settings["bsqft_coefs"] = np.transpose(bsqft_coef.set_index("building_type_name"))
    
    # Assemble forms
    forms = {}
    form_glut = {}
    form_density_type = {}

    #for formid in np.unique(proforma_uses.template_id):
    for form_name in forms_df.index.values:
        #subuse = proforma_uses[proforma_uses.template_id==formid]
        #submerge = pd.merge(blduses, subuse, on='building_type_name', how="left")
        #form_name = subuse.description.values[0]
        #forms[form_name] = submerge.percent_building_sqft.fillna(0).values/100.
        #form_glut[form_name] = subuse.generic_land_use_type_name.values[0]
        #form_density_type[form_name] = subuse.density_type.values[0]
        forms[form_name] = forms_df_extr.loc[form_name].values
        form_glut[form_name] = forms_df.glut.loc[form_name].split(":")
        form_density_type[form_name] = forms_df.density_type.loc[form_name]

    # Conversion similar to sqftproforma._convert_types()
    local_settings["res_ratios"] = {}
    for form in list(forms.keys()):
        forms[form] /= forms[form].sum() # normalize
        local_settings["res_ratios"][form] = pd.Series(forms[form][np.where(local_settings["residential_uses"])]).sum()
            
    all_default_settings = yaml_to_dict(None, yaml_file)
    local_settings["forms"] = forms
    #local_settings["forms_df"] = pd.DataFrame(forms, index = local_settings["uses"]).transpose()
    local_settings["forms_df"] = forms_df_extr
    local_settings["form_glut"] = form_glut
    local_settings["form_density_type"] = form_density_type
    local_settings["form_groups"] = forms_df[["group"]]
    local_settings["forms_to_test"] = None
    local_settings['minimum_floor_space'] = all_default_settings.get('minimum_floor_space', 150)
    local_settings['percent_of_max_profit'] = all_default_settings.get('percent_of_max_profit', 0) # Default is no restriction
    local_settings['percent_of_max_profit_per_group'] = all_default_settings.get('percent_of_max_profit_per_group', False)
    local_settings['proposals_to_keep_per_parcel'] = all_default_settings.get('proposals_to_keep_per_parcel', None)
    local_settings['proposals_to_keep_per_form'] = all_default_settings.get('proposals_to_keep_per_form', None)
    local_settings['proposals_to_keep_per_group'] = all_default_settings.get('proposals_to_keep_per_group', None)
    local_settings['proposal_selection_attribute'] = all_default_settings.get('proposal_selection_attribute', "max_profit")
    local_settings['maximum_proposal_size_restriction'] = all_default_settings.get('maximum_proposal_size_restriction', False)
    local_settings['maximum_proposal_du'] = all_default_settings.get('maximum_proposal_du', 5000)
    local_settings['maximum_proposal_nonres_sqft'] = all_default_settings.get('maximum_proposal_nonres_sqft', 5000000)
    local_settings['land_overhead'] = all_default_settings['land_overhead']
    pf = default_settings
    for attr in list(local_settings.keys()):
        setattr(pf, attr, local_settings[attr])
    pf.reference_dict = sqftproforma.SqFtProFormaReference(**pf.__dict__).reference_dict

    pf = update_sqftproforma_reference(pf)    
    return pf

def update_sqftproforma_reference(pf):
    for name, config in list(pf.reference_dict.keys()):
        if name in ['tcu', 'warehouse']:
            pf.reference_dict[(name, config)]['ave_cost_sqft'][pf.reference_dict[(name, config)].far > pf.max_industrial_height] = np.nan
    return pf      
    

def run_feasibility(parcels, parcel_price_callback,
                    parcel_use_allowed_callback, lookup_modify_callback=None,
                    pipeline=False,
                    cfg=None, **kwargs):
    """
    Execute development feasibility on all development sites

    Parameters
    ----------
    parcels : DataFrame Wrapper
        The data frame wrapper for the parcel data
    parcel_price_callback : function
        A callback which takes each use of the pro forma and returns a series
        with index as parcel_id and value as yearly_rent
    parcel_use_allowed_callback : function
        A callback which takes each form of the pro forma and returns a series
        with index as parcel_id and value and boolean whether the form
        is allowed on the parcel
    pipeline : bool, optional
        If True, removes parcels from consideration if already in dev_sites
        table
    cfg : str, optional
        The name of the yaml file to read pro forma configurations from
    """

    #cfg = misc.config(cfg)
    cfg = str(get_yaml_spec_path(cfg))
    
    # Create default SqFtProForma
    pf = (PSRCSqFtProForma.from_yaml(str_or_buffer=cfg)
          if cfg else PSRCSqFtProForma.from_defaults())
    # Update default values using templates and store
    pf = update_sqftproforma(pf, cfg, **kwargs)
    orca.add_injectable("pf_config", pf)
    
    sites = (pl.remove_pipelined_sites(parcels) if pipeline
             else parcels.local)
    #df = apply_parcel_callbacks(sites, parcel_price_callback,
    #                            pf, **kwargs)
    
    # apply parcel filter
    df = sites.query(pf.parcel_filter)
    
    # compute price for each use
    for use in pf.uses:        
        df[use] = parcel_price_callback(use, pf)
            
    #feasibility = lookup_by_form(df, parcel_use_allowed_callback, pf, **kwargs)
    
    print("Describe of the yearly rent by use")
    print(df[pf.uses].describe())
    logger.info("Yearly rent by use:\n{}".format(df[pf.uses].describe().to_string()))

    # Computing actual feasibility
    d = {}
    forms = pf.forms_to_test or pf.forms
    for form in forms:
        print("Computing feasibility for form %s" % form)
        #if parcel_id_col is not None:
        #    parcels = df[parcel_id_col].unique()
        #    allowed = (parcel_use_allowed_callback(form).loc[parcels])
        #    newdf = df.loc[misc.reindex(allowed, df.parcel_id)]
        #else:
        allowed = parcel_use_allowed_callback(form).loc[df.index]
        newdf = df[allowed.values]
        
        # Core function - computes profitability
        if pf.form_density_type[form] == UNITS_PER_LOT:
            d[form] = pf.lookup_lots(form, newdf, orca.get_table("lot_proposals").local)
        else:
            newdf = newdf[~newdf.lot_forms_only]
            d[form] = pf.lookup(form, newdf, only_built = pf.only_built,
                                pass_through = pf.pass_through, modify_df = lookup_modify_callback)
        # apply parking ratio to res and non-res sqft
        if d[form].size > 0:
            d[form].residential_sqft = d[form].residential_sqft * (1 - d[form].parking_ratio)
            d[form].non_residential_sqft = d[form].non_residential_sqft * (1 - d[form].parking_ratio)

    # Collect results     
    # put feasibility into long format
    form_feas = []
    for form_name in list(d.keys()):
        df_feas_form = d[form_name]
        df_feas_form['form'] = form_name
        form_feas.append(df_feas_form)
    
    feasibility = pd.concat(form_feas, sort=False)
    feasibility['parcel_id'] = feasibility.index.values
    # only defined for the units per lot forms
    for col in ["lot_units", "template_id"]:
        feasibility[col] = feasibility[col].fillna(0).astype("int32")
    
    # remove proposals below the minimum floor space
    feasibility = feasibility[feasibility.building_sqft > pf.minimum_floor_space]
    
    # remove proposals that have more units than the allowed maximum plus what is on the ground
    if pf.maximum_proposal_size_restriction:
        feasibility["current_nonres_sqft"] = parcels["nonres_sqft"] # includes mix-use buildings
        feasibility["current_DU"] = parcels["residential_units"]
        feasibility["ave_unit_size"] = 1000
        feasibility.loc[feasibility.form == "mfr_apartment", "ave_unit_size"] = parcels["ave_unit_size_mf"]
        feasibility.loc[feasibility.form == "sfr", "ave_unit_size"] = parcels["ave_unit_size_sf"]
        feasibility = feasibility[np.logical_or(np.logical_and(np.isin(feasibility.form, ["mfr_apartment", "sfr"]), feasibility.residential_sqft/feasibility.ave_unit_size <= feasibility.current_DU + pf.maximum_proposal_du),
                            np.logical_and(~np.isin(feasibility.form, ["mfr_apartment", "sfr"]), feasibility.non_residential_sqft <= feasibility.current_nonres_sqft + pf.maximum_proposal_nonres_sqft)
                            )]
        feasibility.drop(["current_nonres_sqft", "current_DU", "ave_unit_size"], axis=1, inplace = True)
    
    # add form group
    feasibility = pd.merge(feasibility, pf.form_groups, left_on = "form", right_index = True)
    
    # select only proposals with largest profit per parking and form
    selection_column = pf.proposal_selection_attribute
    feassort = feasibility.sort_values(selection_column, ascending=False)
    feasibility = feassort.groupby([feassort.index, 'form', 'max_profit_far']).head(1)
    
    # keep specified number of proposals per form
    if pf.proposals_to_keep_per_form is not None:
        feassort = feasibility.sort_values(selection_column, ascending=False)
        feasibility = feassort.groupby([feassort.index, 'form']).head(pf.proposals_to_keep_per_form) 
        
    # keep specified number of proposals per group
    if pf.proposals_to_keep_per_group is not None:
        feassort = feasibility.sort_values(selection_column, ascending=False)
        feasibility = feassort.groupby([feassort.index, 'group']).head(pf.proposals_to_keep_per_group) 
        
    # keep specified number of proposals per parcel
    if pf.proposals_to_keep_per_parcel is not None:
        # units per lot proposals do not count, otherwise they would be crowded out by larger projects
        is_lot = feasibility.lot_units > 0
        feassort = feasibility[~is_lot].sort_values(selection_column, ascending=False)
        feasibility = pd.concat([feassort.groupby(feassort.index).head(pf.proposals_to_keep_per_parcel),
                                 feasibility[is_lot]])
    
    # adjust profit so that all parcels get developed, i.e. shift by the maximum negative profit per sqft
    feasibility['parcel_size'] = df.parcel_size
    #feasibility['max_profit_psf'] = feasibility.max_profit / feasibility.building_sqft
    feasibility['max_profit_psf'] = feasibility.max_profit / feasibility.parcel_size
    feasibility['building_sqft_parcel'] = feasibility.groupby([feasibility.index, 'group'])['building_sqft'].transform(max)
    feasibility['max_profit_psf_parcel'] = feasibility.groupby([feasibility.index, 'group'])['max_profit_psf'].transform(max)
    feasibility['max_profit_psf_parcel'].where(~(feasibility.building_sqft_parcel == feasibility.building_sqft), feasibility.max_profit_psf, inplace = True)
    feasibility['max_profit_orig'] = feasibility['max_profit']
    if (feasibility.max_profit_psf_parcel < 0).any():
        feasibility.loc[np.logical_and(feasibility.max_profit_psf < feasibility.max_profit_psf_parcel, feasibility.building_sqft < feasibility.building_sqft_parcel), 'max_profit_psf'] = np.nan
        #feasibility.loc[feasibility.building_sqft < feasibility.building_sqft_parcel, 'max_profit_psf'] = np.nan
        
        feasibility.loc[feasibility.max_profit_psf_parcel < -100, 'max_profit_psf_parcel'] = -100
        max_neg_profit_psf = feasibility.loc[feasibility.max_profit_psf_parcel < 0].max_profit_psf_parcel.min() - 0.001
        #feasibility['max_profit'] = feasibility['max_profit_orig'] - max_neg_profit_psf*feasibility.building_sqft
        feasibility['max_profit'] = feasibility['max_profit_orig'] - max_neg_profit_psf*feasibility.parcel_size
        # adjust max_profit of proposals where all proposals per parcels would be eliminated (all < -100). 
        # Set the profit so that the profit per sqft is 0.001 (thus will have a low weight)
        iadj = np.logical_and(~np.isnan(feasibility.max_profit_psf), feasibility.max_profit < 0)
        #feasibility.loc[iadj, 'max_profit'] = 0.001 * feasibility.loc[iadj, 'building_sqft']
        feasibility.loc[iadj, 'max_profit'] = 0.001 * feasibility.loc[iadj, 'parcel_size']
        
    feasibility.drop(['max_profit_psf_parcel', 'max_profit_psf', 'building_sqft_parcel'], axis=1, inplace = True)

    # remove proposals with negative adjusted profit
    feasibility = feasibility[feasibility.max_profit > 0]
    
    # keep proposals with profit within given percentage of max profit (per group or per parcel)
    if pf.percent_of_max_profit > 0:
        if pf.percent_of_max_profit_per_group:
            feasibility['max_profit_parcel'] = feasibility.groupby([feasibility.index, 'group'])[selection_column].transform(max)
        else:
            feasibility['max_profit_parcel'] = feasibility.groupby(feasibility.index)[selection_column].transform(max)
        feasibility['ratio'] = feasibility[selection_column]/feasibility.max_profit_parcel
        feasibility = feasibility[feasibility.ratio >= pf.percent_of_max_profit / 100.]
        feasibility.drop(['max_profit_parcel', 'ratio'], axis=1, inplace = True)
        
    feasibility.index.name = 'parcel_id'
    
    # normalize weights within groups (divide by the number of proposals within each group)
    feasibility['max_profit'] = feasibility.max_profit / feasibility.groupby([feasibility.index, 'group'])["max_profit"].transform("count")
    
    # add attribute that enumerates proposals (can be used as a unique index)
    feasibility["feasibility_id"] = np.arange(1, len(feasibility)+1, dtype = "int32")
    # create a dataset with disaggregated sqft by building type
    feas_bt = pd.merge(feasibility.loc[:, ["form", "feasibility_id", "residential_sqft", "non_residential_sqft", "lot_units"]], pf.forms_df, left_on = "form", right_index = True)
    feas_bt.set_index(['form'], append = True, inplace = True)
    feas_bt[pf.uses] = feas_bt[pf.uses].multiply(feas_bt.non_residential_sqft+feas_bt.residential_sqft, axis = "index")
    # re-weight within res and non-res
    #w = feas_bt[pf.uses[pf.residential_uses.values == 1]]
    #s = w.sum(axis = 1)
    #w.loc[s > 0, :] = w.loc[s > 0, :].div(s.loc[s > 0, :], axis = 0)
    #feas_bt[pf.uses[pf.residential_uses.values == 1]] = w.multiply(feas_bt.residential_sqft, axis = "index")
    #w = feas_bt[pf.uses[pf.residential_uses.values == 0]]
    #s = w.sum(axis = 1)
    #w.loc[s > 0, :] = w.loc[s > 0, :].div(s.loc[s > 0, :], axis = 0)
    #feas_bt[pf.uses[pf.residential_uses.values == 0]] = w.multiply(feas_bt.non_residential_sqft, axis = "index")
    orca.add_table('feasibility_bt', feas_bt)
           
    orca.add_table('feasibility', feasibility)
    return feasibility

class PSRCSqFtProForma(sqftproforma.SqFtProForma):
    
    def _financing_costs(self, construction_costs, months):
        loan_amount = construction_costs * self.loan_to_cost_ratio
        interest = (loan_amount
                    * self.drawdown_factor
                    * (self.interest_rate / 12 * months))
        points = loan_amount * self.loan_fees
        return interest + points

    def lookup_lots(self, form, df, lot_proposals):
        """
        Equivalent of lookup() for forms with density type units_per_lot. The size of the building 
        is given by the proposal instead of being selected from the list of FARs. 
        Costs and revenues are computed as for the other forms, assuming surface parking.

        Parameters
        ----------
        form : str
            Name of form
        df : DataFrame
            DataFrame of developable sites/parcels, as passed to lookup()
        lot_proposals : DataFrame
            Columns parcel_id, template_id, form, units and building_sqft. 
            There can be multiple proposals per parcel.

        Returns
        -------
        DataFrame with the same columns as lookup(), plus lot_units and template_id
        """
        lots = lot_proposals[(lot_proposals.form == form) & lot_proposals.parcel_id.isin(df.index)]
        if len(lots) == 0:
            return pd.DataFrame()
        df = df.loc[lots.parcel_id]
        building_sqft = lots.building_sqft.values.astype("float64")
        fars = building_sqft / df.parcel_size.values
        
        # costs, height and construction time for the exact FARs
        config = {**self.__dict__, "fars": fars, "forms": {form: self.forms[form]}, "parking_configs": ["surface"]}
        dev_info = sqftproforma.SqFtProFormaReference(**config).reference_dict[(form, "surface")]
        months = dev_info.construction_months.values
        
        building_costs = building_sqft * dev_info.ave_cost_sqft.values
        total_construction_costs = building_costs + df.land_cost.values
        financing_costs = self._financing_costs(total_construction_costs, months)
        total_development_costs = total_construction_costs + financing_costs
        building_revenue = (building_sqft * self.building_efficiency 
                            * np.dot(df[self.uses], self.forms[form]) / self.cap_rate)
        
        resratio = self.res_ratios[form]
        outdf = pd.DataFrame({
            'building_sqft': building_sqft,
            'building_cost': building_costs,
            'parking_ratio': 0.0,
            'stories': dev_info.stories.values,
            'total_cost': total_development_costs,
            'building_revenue': building_revenue,
            'max_profit_far': fars,
            'max_profit': building_revenue - total_development_costs,
            'parking_config': "surface",
            'construction_time': months,
            'financing_cost': financing_costs,
            'residential_sqft': building_sqft * self.building_efficiency * resratio,
            'non_residential_sqft': building_sqft * self.building_efficiency * (1 - resratio),
            'lot_units': lots.units.values,
            'template_id': lots.template_id.values
        }, index=df.index)
        # remove proposals that are too high or where costs or prices are not available
        outdf = outdf[(dev_info.height.values <= df.max_height.values + .01) & outdf.max_profit.notna().values]
        if self.only_built:
            outdf = outdf[outdf.max_profit > 0]
        return outdf

    def _net_land_share(self, df, form, residential):
        # share of land net of overhead for the residential or non-residential uses of the form
        use_shares = {use: share for use, share, is_res in zip(self.uses, self.forms[form], self.residential_uses)
                      if bool(is_res) == residential and share > 0}
        return net_land_share(self.land_overhead, use_shares, df)

    def _min_max_fars(self, df, resratio, form):
        """
        This updates the parent method - we do not want to minimize between far 
        from dua and far. The density limits (max_dua, max_far) apply to the whole lot 
        and are reduced by land overhead. Lot coverage only applies to the height limit.
        Parameters
        ----------
        df : DataFrame
            DataFrame of developable sites/parcels passed to lookup() method
        resratio : numeric
            Residential ratio for this form
        form : str
            Name of form

        Returns
        -------
        Series
        """    
        
        df['max_far_from_heights_times_coverage'] = df.max_far_from_heights * df.max_coverage
        if resratio < 0.9999:
            df['max_far_net'] = df.max_far * self._net_land_share(df, form, residential=False)
        
        if 'max_dua' in df.columns and resratio > 0:
            # if max_dua is in the data frame, ave_unit_size must also be there
            assert 'ave_unit_size' in df.columns

            df['max_far_from_dua'] = (
                # this is the max_dua times the parcel size in acres, which
                # gives the number of units that are allowable on the parcel
                df.max_dua * (df.parcel_size / 43560) *

                # times by the average unit size which gives the square footage
                # of those units
                df.ave_unit_size /

                # divided by the building efficiency which is a
                # factor that indicates that the actual units are not the whole
                # FAR of the building
                self.building_efficiency /

                # divided by the resratio which is a  factor that indicates
                # that the actual units are not the only use of the building
                resratio /
                
                # divided by the parcel size again in order to get FAR.
                # I recognize that parcel_size actually
                # cancels here as it should, but the calc was hard to get right
                # and it's just so much more transparent to have it in there
                # twice
                
                df.parcel_size
            )
            # net of land overhead
            df['max_far_from_dua_net'] = df['max_far_from_dua'] * self._net_land_share(df, form, residential=True)
            
            if resratio >= 0.9999:
                df['max_far_total'] = df.max_far_from_dua_net
            else:
                # if it is a real mix of res and non-res, sum max_far and max_far_from_dua 
                #df['max_far_total'] = np.where(np.isnan(df.max_far), df.max_far_from_dua, df.max_far + df.max_far_from_dua)
                # if it is a real mix of res and non-res, do a linear combination of max_far and max_far_from_dua 
                df['max_far_total'] = np.where(np.isnan(df.max_far), df.max_far_from_dua_net, (1-resratio) * df.max_far_net + resratio * df.max_far_from_dua_net)                
                # if it is a real mix of res and non-res, assume 
                #df['max_far_total'] = np.where(np.isnan(df.max_far), df.max_far_from_dua, df[['max_far', 'max_far_from_dua']].min(axis = 1))
            #return df[['max_far', 'max_far_from_dua', 'max_far_from_heights']].min(axis=1)
        else:
            # if max_far is given than take that otherwise max_far_from_heights
            df['max_far_total'] = np.where(np.isnan(df.max_far), df.max_far_from_heights_times_coverage, df.max_far_net)
        # cap at max_far_from_heights
        return df[['max_far_total', 'max_far_from_heights_times_coverage']].min(axis=1)
        
    def check_is_reasonable(self):
        fars = pd.Series(self.fars)
        #assert len(fars[fars > 20]) == 0
        assert len(fars[fars <= 0]) == 0
        for k, v in list(self.forms.items()):
            assert isinstance(v, dict)
            for k2, v2 in list(self.forms[k].items()):
                assert isinstance(k2, str)
                assert isinstance(v2, float)
            for k2, v2 in list(self.forms[k].items()):
                assert isinstance(k2, str)
                assert isinstance(v2, float)
        for k, v in list(self.parking_rates.items()):
            assert isinstance(k, str)
            assert k in self.uses
            assert 0 <= v < 5
        for k, v in list(self.parking_sqft_d.items()):
            assert isinstance(k, str)
            assert k in self.parking_configs
            assert 50 <= v <= 1000
        for k, v in list(self.parking_sqft_d.items()):
            assert isinstance(k, str)
            assert k in self.parking_cost_d
            assert 10 <= v <= 300
        for v in self.heights_for_costs:
            assert isinstance(v, int) or isinstance(v, float)
            if np.isinf(v):
                continue
            assert 0 <= v <= 1000
        for k, v in list(self.costs.items()):
            assert isinstance(k, str)
            assert k in self.uses
            for i in v:
                assert 10 < i < 1000
                
                
    def _lookup_parking_cfg(self, form, parking_config, df,
                            modify_df, modify_revenues, modify_costs,
                            modify_profits):
        """
        This is the core square foot pro forma calculation. For each form and
        parking configuration, generate DataFrame with profitability
        information

        Parameters
        ----------
        form : str
            Name of form
        parking_config : str
            Name of parking configuration
        df : DataFrame
            DataFrame of developable sites/parcels passed to lookup() method
        modify_df : func
            Function to modify lookup DataFrame before profit calculations.
            Must have (self, form, df) as parameters.
        modify_revenues : func
            Function to modify revenue ndarray during profit calculations.
            Must have (self, form, df, revenues) as parameters.
        modify_costs : func
            Function to modify cost ndarray during profit calculations.
            Must have (self, form, df, costs) as parameters.
        modify_profits : func
            Function to modify profit ndarray during profit calculations.
            Must have (self, form, df, profits) as parameters.

        Returns
        -------
        outdf : DataFrame
        """
        # don't really mean to edit the df that's passed in
        df = df.copy()

        # Reference table for this form and parking configuration
        dev_info = self.reference_dict[(form, parking_config)]

        # Helper values
        cost_sqft_col = columnize(dev_info.ave_cost_sqft.values)
        cost_sqft_index_col = columnize(dev_info.index.values)
        parking_sqft_ratio = columnize(dev_info.parking_sqft_ratio.values)
        heights = columnize(dev_info.height.values)
        months = columnize(dev_info.construction_months.values)
        resratio = self.res_ratios[form]
        nonresratio = 1.0 - resratio
        

        # Allow for user modification of DataFrame here
        df = modify_df(self, form, df) if modify_df else df

        # ZONING FILTERS
        # Minimize between max_fars and max_heights
        df['max_far_from_heights'] = df.max_height / self.height_per_story

        df['min_max_fars'] = self._min_max_fars(df, resratio, form)

        if self.only_built:
            df = df.query('min_max_fars > 0 and parcel_size > 0')

        # turn fars and heights into nans which are not allowed by zoning
        # (so we can fillna with one of the other zoning constraints)
        fars = np.repeat(cost_sqft_index_col, len(df.index), axis=1)
        mask = ~np.isnan(fars)  # mask out existing nans for safer comparison
        if form == "mfr_apartment":
            min_far_ratio = 0.6
        else:
            min_far_ratio = 0.4
        mask *= np.logical_or(np.nan_to_num(fars) > df.min_max_fars.values + .01 * df.min_max_fars.values, 
                              np.logical_and(np.nan_to_num(fars) < df.min_max_fars.values*min_far_ratio, np.nan_to_num(fars)*df.parcel_size.values < 500000))
        fars[mask] = np.nan

        heights = np.repeat(heights, len(df.index), axis=1)
        mask = ~np.isnan(heights)
        mask *= np.nan_to_num(heights) > df.max_height.values + .01
        fars[mask] = np.nan

        # PROFIT CALCULATION
        # parcel sizes * possible fars
        building_bulks = fars * df.parcel_size.values

        # cost to build the new building
        building_costs = building_bulks * cost_sqft_col

        # add cost to buy the current building
        total_construction_costs = building_costs + df.land_cost.values
        #total_construction_costs = building_costs
        
        # Financing costs
        months = np.repeat(months, len(df.index), axis=1)
        total_financing_costs = self._financing_costs(total_construction_costs, months)
        total_development_costs = (total_construction_costs
                                   + total_financing_costs)
        #total_development_costs = total_construction_costs

        # rent to make for the new building

        #rent = 0 * building_bulks
        #for use in self.uses[self.forms[form] > 0]:
            #bblk = building_bulks * self.forms[use]
        #    rent = rent +  self.forms_df.ix[form][use] * np.exp(df[use][np.newaxis, :] + np.log(building_bulks) * self.bsqft_coefs[use].values)
        #rent = rent / building_bulks
        df['weighted_rent'] = np.dot(df[self.uses], self.forms[form])
        #df['weighted_rent'] = np.dot(rent, self.forms[form])
        building_revenue = (building_bulks
                            * (1 - parking_sqft_ratio)
                            * self.building_efficiency
                            * df.weighted_rent.values
                            #* rent
                            / self.cap_rate)

        # profit for each form, including user modification of
        # revenues, costs, and/or profits

        building_revenue = (modify_revenues(self, form, df, building_revenue)
                            if modify_revenues else building_revenue)

        total_development_costs = (
            modify_costs(self, form, df, total_development_costs)
            if modify_costs else total_development_costs)

        profit = building_revenue - total_development_costs
        
        #profit = building_revenue

        profit = (modify_profits(self, form, df, profit)
                  if modify_profits else profit)

        profit = profit.astype('float')
        profit[np.isnan(profit)] = -np.inf

        if self.proposals_to_keep > 1:
            maxprofit_sorted_indexes = np.argsort(-profit, axis=0)
            maxprofitind = maxprofit_sorted_indexes[:self.proposals_to_keep]
        else:
            maxprofitind = np.argmax(profit, axis=0)

        def twod_get(indexes, arr):
            if indexes.ndim == 1:
                return arr[indexes, np.arange(indexes.size)].astype('float')
            elif indexes.ndim == 2:
                arr = arr[indexes, np.arange(indexes.shape[1])]
                return arr.astype('float').flatten()

        if self.proposals_to_keep == 1:
            outdf_index = df.index
        else:
            outdf_index = np.tile(df.index, self.proposals_to_keep)

        outdf = pd.DataFrame({
            'building_sqft': twod_get(maxprofitind, building_bulks),
            'building_cost': twod_get(maxprofitind, building_costs),
            'parking_ratio': parking_sqft_ratio[maxprofitind].flatten(),
            'stories': twod_get(maxprofitind,
                                heights) / self.height_per_story,
            'total_cost': twod_get(maxprofitind, total_development_costs),
            'building_revenue': twod_get(maxprofitind, building_revenue),
            'max_profit_far': twod_get(maxprofitind, fars),
            'max_profit': twod_get(maxprofitind, profit),
            'parking_config': parking_config,
            'construction_time': twod_get(maxprofitind, months),
            'financing_cost': twod_get(maxprofitind, total_financing_costs)
        }, index=outdf_index)

        if self.pass_through:
            outdf[self.pass_through] = df[self.pass_through]

        outdf["residential_sqft"] = (outdf.building_sqft *
                                     self.building_efficiency *
                                     resratio)
        outdf["non_residential_sqft"] = (outdf.building_sqft *
                                         self.building_efficiency *
                                         nonresratio)

        if self.only_built:
            outdf = outdf.query('max_profit > 0').copy()
        else:
            outdf = outdf.loc[outdf.max_profit != -np.inf].copy()

        return outdf