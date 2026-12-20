#%% Correct directory for importing custom modules
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

#%% Imports
import numpy as np

import modules.ckm as ckm
import modules.unitarity as unitarity

#%% CKM matrix

# CKM matrix construction
# Accepts the 4 CKM parameters (PDG) and returns the matrix

# From PDG2024 global fit:
theta_12 = 13.00
theta_13 = 0.214
theta_23 = 2.40
delta = 65.7 # degrees

V, V_mag = ckm.CKM_matrix(theta_12, theta_13, theta_23, delta) # converted to radians

print(V)

#%% Unitarity check

deviation_U = unitarity.check_unitarity(V)

print(np.abs(deviation_U), 
      "\n ------------------------------------------------------------ \n" +
      "Max.deviation: \n",
      np.max(np.abs(deviation_U))) # absolute deviation from unitarity

#%% Jarlskog invariant calculation

J = ckm.Jarlskog(theta_12, theta_13, theta_23, delta)

J_exp_max = ckm.Jarlskog(theta_12, theta_13, theta_23, 90) # delta is unconstrained

print(f"{'Experimental J:':<20} {J:.6e}")
print(f"{'Experimental Jmax:':<20} {J_exp_max:.6e}")

#%% Test
element = np.real(V[1,1])
print(element)

#%% Calculate magnitudes and phases of elements

V_mags = np.empty((3,3)) # matrix of magnitudes, should be same as V_mag
V_angles = np.empty((3,3)) # matrix of angles to real axis

for i in range(3):
    for j in range(3):
        V_mags[i,j] = np.linalg.norm(V[i,j])
        real = np.real(V[i, j])
        imaginary = np.imag(V[i, j])
        V_angles[i,j] = np.arctan2(imaginary, real) # radians

V_mags, V_angles

