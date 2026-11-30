# Tunable profile-generation parameters
LOCAL_PROFILE_CSV = "local_analysis_results/All_Plots_new/energy_conserving_nK_TN10_TQstar3_nBN3n0_B180.csv"
T_N = 10.0
N_B_N_OVER_N0 = 3.0
B_ONE_FOURTH_MEV = 180.0
A_QSTAR_TARGET = 0.538
T_QSTAR_TARGET = 7.0
T_QSTAR_TOLERANCE = 0.01
A_QSTAR_TOLERANCE = 5.0e-6
AQSTAR_CONTINUATION = (0.400, 0.42, 0.44, 0.460, A_QSTAR_TARGET)
TAIL_EPS = 1.0e-3
N_MESH = 40
TOL_BVP = 1.0e-4
MAX_NODES = 5000
INITIAL_JB_GUESS = 1.73935
JB_BOUNDS = (1.0e-4, 5.0)
M_S = 0.0
NM_TYPE = "PNM"
N0_FM3 = 0.16

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

import RMFsolver.constants as const
import RMFsolver.RMFparameter as para
import RMFsolver.phase_velocity as phase_velocity

phase_velocity = importlib.reload(phase_velocity)
LOCAL_PROFILE_CSV = Path(LOCAL_PROFILE_CSV)
n0_mev3 = N0_FM3 * const.MeV_fm**3
nB_N = N_B_N_OVER_N0 * n0_mev3
LOCAL_PROFILE_CSV.parent.mkdir(parents=True, exist_ok=True)
