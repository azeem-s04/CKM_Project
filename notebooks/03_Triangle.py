#%% Preamble

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


import numpy as np
import matplotlib.pyplot as plt

import modules.ckm as ckm
import modules.unitarity as unitarity

#%% Set up CKM matrix

# From PDG2026 global fit (all in degrees):
theta_12 = 13.01
theta_13 = 0.216
theta_23 = 2.40
delta = 66.1
rho_bar_PDG = 0.1576
eta_bar_PDG = 0.3556
alpha_PDG = 84.1
beta_PDG = 22.6
gamma_PDG = 66.4

# Calculate complex elements
V, V_mag = ckm.CKM_matrix(theta_12, theta_13, theta_23, delta)

Vud = V[0,0]
Vus = V[0,1]
Vub = V[0,2]

Vcd = V[1,0]
Vcs = V[1,1]
Vcb = V[1,2]

Vtd = V[2,0]
Vts = V[2,1]
Vtb = V[2,2]

#%% Set up unitarity triangle

# Calculating the 3 complex vectors for the unitarity triangle
z1, z2, z3 = unitarity.unitarity_relations(V, triangle="column_db",
                                           plot=False, text=False)

closed_residual = np.abs(z1 + z2 + z3) # zero if triangle is closed
# print(closed_residual)

#%% Construct normalised unitarity triangle

# Normalise lengths:
w1 = z1 / z2 # apex to origin
w2 = z2 / z2 # origin to (1,0)
w3 = z3 / z2 # (1,0) to apex

# Extract apex components
rho_bar = -w1.real # -w1 to go from origin to apex
eta_bar = -w1.imag

#print(f"rho_bar = {rho_bar:.6f}\neta_bar = {eta_bar:.6f}")

# Triangle vertices:
A = (0, 0)
B = (1,0)
C = (rho_bar, eta_bar)

print(f"Triangle vertices:\nA = {A}\nB = {B}\nC = {C}")

#%% Calculating angles

beta = np.atan2(abs(eta_bar), abs(1 - rho_bar))
gamma = np.atan2(abs(eta_bar), abs(rho_bar))
alpha = np.acos((np.abs(w1)**2 + np.abs(w3)**2 - np.abs(w2)**2)
                /(2 * np.abs(w1) * np.abs(w3)))

# Converting from rad to deg:
alpha, beta, gamma = np.rad2deg([alpha, beta, gamma])

#print(alpha, beta, gamma)

# Verify sum of angles
sum = alpha + beta + gamma

print(f"alpha = {alpha:.6f}\nbeta = {beta:.6f}\ngamma = {gamma:.6f}\nsum = {sum:.6f}")

#%% Plotting triangle

fig, ax = plt.subplots(figsize=(7,6))


vectors = [w2, w3, w1] 
origin = 0 + 0j
    
for i, v in enumerate(vectors, start=1):
    
    x = v.real
    y = v.imag
    
    ax.quiver(origin.real, origin.imag, x, y,
              angles='xy', scale_units='xy', scale=1,
              color='black')
    
    origin += v
    
ax.axhline(0, color='lightgray', linewidth=0.8, ls='--')
ax.axvline(0, color='lightgray', linewidth=0.8, ls='--')

# Labelling vertices
ax.text(-0.01, -0.014, r'$(0,0)$', fontsize=17,
        ha='center', va='top')

ax.text(0.97, -0.014, r'$(1,0)$', fontsize=17,
        ha='center', va='top')

ax.text(0.175, 0.361, 
        r'$(\bar{\rho},\bar{\eta})$', fontsize=17,
        ha='center', va='bottom')

# Labelling non-unit sides

ax.text(0.732, 0.17,
        r'$\left| \frac{V_{td} V_{tb}^{*}}{V_{cd} V_{cb}^{*}} \right|$', fontsize=17)

ax.text(-0.18, 0.17,
        r'$\left| \frac{V_{ud} V_{ub}^{*}}{V_{cd} V_{cb}^{*}} \right|$', fontsize=17)

# Labelling internal angles
ax.text(0.05, 0.035, r"$\gamma$", fontsize=17)
ax.text(0.75, 0.026, r"$\beta$", fontsize=17)
ax.text(0.165, 0.265, r"$\alpha$", fontsize=17)

# Angle arcs
from matplotlib.patches import Arc

arc_gamma = Arc((0, 0), 0.25, 0.25,
                angle=0, theta1=0, theta2=gamma,
                color='black', linewidth=1.0)

arc_beta = Arc((1, 0), 0.38, 0.38,
               angle=0, theta1=180-beta, theta2=180,
               color='black', linewidth=1.0)

arc_alpha = Arc((rho_bar, eta_bar), 0.25, 0.25,
                angle=0, theta1=180+gamma, theta2=360-beta,
                color='black', linewidth=1.0)

ax.add_patch(arc_gamma)
ax.add_patch(arc_beta)
ax.add_patch(arc_alpha)

ax.set_xlabel(r"$\mathrm{Re}(z)$", fontsize=17)
ax.set_ylabel(r"$\mathrm{Im}(z)$", fontsize=17)
ax.set_title("Unitarity triangle", fontsize=17)

ax.set_xlim(-0.23, 1.08)
ax.set_ylim(-0.09, 0.47)

ax.tick_params(axis="both", labelsize=15)
ax.set_aspect('equal', adjustable='box')

plt.show()

fig.savefig("figures/CKM_unitarity_triangle.svg",
            format="svg", bbox_inches="tight")

#%% Varying delta

theta_12 = np.array([13.01])
theta_13 = np.array([0.216])
theta_23 = np.array([2.40])
delta = np.array([40, 50, 60, 70])

varying_delta = "figures/varying_ckm_parameters/varying_delta.svg"

results = unitarity.unitarity_triangle(theta_12, theta_13, theta_23, delta,
                                       legend=True, ghosts='delta', save=True,
                                       path=varying_delta)

#%% Varying theta_12

theta_12 = np.array([12, 13.01, 14])
theta_13 = np.array([0.216])
theta_23 = np.array([2.40])
delta = np.array([66.1])

varying_theta_12 = "figures/varying_ckm_parameters/varying_theta12.svg"

results = unitarity.unitarity_triangle(theta_12, theta_13, theta_23, delta,
                                       legend=True, ghosts='theta_12', save=True,
                                       path=varying_theta_12)

#%% Varying theta_13

theta_12 = np.array([13.01])
theta_13 = np.array([0.166, 0.216, 0.266])
theta_23 = np.array([2.40])
delta = np.array([66.1])

varying_theta_13 = "figures/varying_ckm_parameters/varying_theta13.svg"
varying_theta_23 = "figures/varying_ckm_parameters/varying_theta23.svg"

results = unitarity.unitarity_triangle(theta_12, theta_13, theta_23, delta,
                                       legend=True, ghosts='theta_13', save=True,
                                       path=varying_theta_13)

#%% Varying theta_23

theta_12 = np.array([13.01])
theta_13 = np.array([0.216])
theta_23 = np.array([1.9, 2.40, 2.9])
delta = np.array([66.1])

varying_theta_23 = "figures/varying_ckm_parameters/varying_theta23.svg"

results = unitarity.unitarity_triangle(theta_12, theta_13, theta_23, delta,
                                       legend=True, ghosts='theta_23', save=True,
                                       path=varying_theta_23)
