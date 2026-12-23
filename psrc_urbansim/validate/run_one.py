"""Run one seeded simulation. Started as a subprocess by reference.py."""
import random
import sys

import numpy as np


def main(configs_dir, seed):
    from psrc_urbansim.cli.run_simulation import run_model
    # Seed after the imports, so that import side effects cannot shift the random stream.
    random.seed(seed)
    np.random.seed(seed)
    run_model(configs_dir)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
