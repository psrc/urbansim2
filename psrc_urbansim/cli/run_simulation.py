import os
#import urbansim_defaults.models
import psrc_urbansim.src.models
import psrc_urbansim.workplace_models
import psrc_urbansim.src.developer_models
import orca
import logging
import pandas as pd
import psrc_urbansim.vars.variables_interactions
import psrc_urbansim.vars.variables_generic
from urbansim.utils import yamlio
from urbansim.utils import misc
import pandas as pd
from urbansim.utils import yamlio
from urbansim.utils import misc
from os import sys
import argparse
import yaml
from pathlib import Path
from psrc_urbansim.src.cli_utils import (
    timestr, add_model_run_args, copy_configs, create_run_dir, get_run_note,
    resolve_config_paths, tables_in_base_year, track_run, write_run_readme)

debug = False # switch this to True for detailed debug messages
log_into_file = True # should log messages go into a file (True) or be printed into the console (False)

FORMAT = '%(asctime)s %(name)s %(levelname)s %(message)s'

if debug:
     loglevel = logging.DEBUG
else:
     loglevel = logging.INFO

@orca.injectable('simfile')
def simfile(config, output_run_dir):
     outfile = output_run_dir / ("results_sim_" + timestr + ".h5")
     outfile.parent.mkdir(parents=True, exist_ok=True)
     if os.path.exists(outfile):
          os.remove(outfile)
     return str(outfile)

# @orca.injectable('settings', cache=True)
# def settings(configs_dir):
#     settings = yaml.safe_load(open(Path(f"{configs_dir}/settings.yaml")))
#     orca.settings = settings
#     return settings


# @orca.injectable('simfile')
# def simfile():
#      return "simresult20220222test.h5"

# # remove results file if exists
# outfile = simfile()
# if os.path.exists(outfile):
#      os.remove(outfile)


def run_model(configs_dir, run_name=None, note=None):
     config = yaml.safe_load(open(Path(f"{configs_dir}/settings.yaml")))
     resolve_config_paths(config, configs_dir)
     output_run_dir = create_run_dir(config['output_dir'], "run_sim", run_name)
     copy_configs(configs_dir, output_run_dir)
     write_run_readme(output_run_dir, config, run_name, note)
     print(f"Run folder: {output_run_dir}")

     with track_run(output_run_dir):
          _run_model(config, configs_dir, output_run_dir)


def _run_model(config, configs_dir, output_run_dir):
     # Set up logging into the output directory
     log_file = None
     if log_into_file:
          if debug:
               log_file = str(output_run_dir / ("log_simulation_debug_" + timestr + ".txt"))
          else:
               log_file = str(output_run_dir / ("log_simulation_" + timestr + ".txt"))
     logging.basicConfig(level = loglevel, filename = log_file, format = FORMAT, datefmt = '%H:%M:%S', filemode = 'w', force = True)

     orca.settings = config
     orca.injectable('settings', cache=True)(lambda: config)
     my_store = pd.HDFStore(Path(config['data_dir']) / config["store"],mode='r')
     orca.add_injectable('store', my_store, cache=True)
     orca.add_injectable('configs_dir', configs_dir, cache=True)
     #config = settings(configs_dir)
     #os.environ['DATA_HOME'] = config['data_dir']
     orca.add_injectable('output_run_dir', output_run_dir, cache=True)
     outfile = simfile(config, output_run_dir)
     
     orca.run([
     "start_year",
     # Misc
     #######
     #"update_misc_building_columns",
     "update_household_previous_building_id",
     "update_buildings_lag1",
     
     # REPM
     #######
     "repmres_simulate",          # residential REPM
     "repmnr_simulate",           # non-residential REPM
     
     # Developer 
     #######
     #"process_mpds",
     "proforma_feasibility",
     "developer_picker",

    # Household models
    #######
     "households_transition",     # households transition
     "households_relocation",     # households relocation model
     "hlcm_simulate",
    
    # Employment models
    #######
     "jobs_transition",           # jobs transition
     "jobs_relocation",
     "elcm_simulate",             # employment location choice
     "update_persons_jobs",
     "governmental_jobs_scaling",
    
    # Workplace models
    #######    
    "wahcm_simulate",
    "wplcm_simulate",
    "end_year"],
    iter_vars= range(config['start_year'], config['end_year'] + 1),
    data_out=outfile, 
    out_base_tables=tables_in_base_year(config),
    compress=True, out_run_local=True)


     logging.info('Simulation finished')

def run(args):
    run_model(args.configs_dir, args.name, get_run_note(args.note))
    sys.exit()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_model_run_args(parser)
    args = parser.parse_args()
    sys.exit(run(args))