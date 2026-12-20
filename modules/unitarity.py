import numpy as np
import matplotlib.pyplot as plt
import modules.ckm as ckm

def check_unitarity(A):
    #from numpy import matrix
    
    if np.shape(A)[0] == np.shape(A)[1]:
        #A_dagger = matrix.getH(A) # Hermitian conjugate of A
        A_dagger = A.conj().T
        
        return np.matmul(A_dagger, A) - np.identity(np.shape(A)[0])
    else:
        raise ValueError("Input must be a square matrix")
        

def unitarity_relations(V, triangle="column_db", residuals=False,
                        text=False, plot=True, save=True):
    
    triangle = triangle.lower() # convert to lowercase regardless of input case
    
    V = np.asarray(V, dtype=complex)
    
    # Check if input is a 3x3 matrix
    if np.shape(V) == (3, 3):
        
        if residuals == True: # if we want to find the residuals
        
            Vdag = V.conj().T
            
            A = np.matmul(Vdag, V)
            B = np.matmul(V, Vdag)
            
            # 3 orthogonality relations for columns of V:
                
            col_1 = A[0][1]
            col_2 = A[0][2]
            col_3 = A[1][2]
            
            # 3 orthogonality relations for rows of V:
                
            row_1 = B[0][1]
            row_2 = B[0][2]
            row_3 = B[1][2]
            
            return col_1, col_2, col_3, row_1, row_2, row_3
        
        if residuals==False:
            pass
        
        if triangle == "column_db":
            v1 = V[0,0] * np.conj(V[0,2])
            v2 = V[1,0] * np.conj(V[1,2])
            v3 = V[2,0] * np.conj(V[2,2])
        
        elif triangle == "column_sb":
            v1 = V[0,1] * np.conj(V[0,2])
            v2 = V[1,1] * np.conj(V[1,2])
            v3 = V[2,1] * np.conj(V[2,2])
     
        elif triangle == "column_ds":
            v1 = V[0,0] * np.conj(V[0,1])
            v2 = V[1,0] * np.conj(V[1,1])
            v3 = V[2,0] * np.conj(V[2,1])
            
        elif triangle == "row_ut":
            v1 = V[0,0] * np.conj(V[2,0])
            v2 = V[0,1] * np.conj(V[2,1])
            v3 = V[0,2] * np.conj(V[2,2])
        
        elif triangle == "row_ct":
            v1 = V[1,0] * np.conj(V[2,0])
            v2 = V[1,1] * np.conj(V[2,1])
            v3 = V[1,2] * np.conj(V[2,2])
        
        elif triangle == "row_uc":
            v1 = V[0,0] * np.conj(V[1,0])
            v2 = V[0,1] * np.conj(V[1,1])
            v3 = V[0,2] * np.conj(V[1,2])
            
        else:
            raise ValueError("Invalid argument.")
        
        vectors = [v1, v2, v3]
        
        for i, v in enumerate(vectors, start=1):
            magnitude = np.abs(v)
            angle = np.angle(v, deg=True) # degrees
            
            
            if text==True:
                print(f"Vector {i}: |v| = {magnitude:.3e}, "
                      f"angle = {angle:.3f} deg")
            
            if text==False:
                pass
        
        if plot==True:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(7, 7))
            
            origin = 0 + 0j
            
            for i, v in enumerate(vectors, start=1):
                
                x = v.real
                y = v.imag
                
                ax.quiver(origin.real, origin.imag, x, y,
                          angles='xy', scale_units='xy', scale=1,
                          label=f"v{i}")
                
                ax.text(origin.real + x/2, origin.imag + y/2,
                        f"v{i}", fontsize=17)
                
                origin += v # construct v_i+1 from tip of v_i
                
            ax.axhline(0, color='black', linewidth=0.8)
            ax.axvline(0, color='black', linewidth=0.8)
        
            ax.set_xlabel("Re($z$)")
            ax.set_ylabel("Im($z$)")
            ax.set_title(f"{triangle}")
            
            if save == True:
                fig.savefig("figures/column_bd_triangle.svg", format="svg",
                            bbox_inches="tight")

            plt.show()
        
        else:
            pass
        
        return vectors
    
    else:
        raise ValueError("Input must be a 3 x 3 matrix.")

def plot_unitarity_triangles(V, save=True):
    
    triangles = ["column_db", "column_sb", "column_ds",
                 "row_ut", "row_ct", "row_uc"]
    
    fig, ax = plt.subplots(figsize=(11,11))
    
    colours = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
    
    for m, colour in zip(triangles, colours):
        vectors = unitarity_relations(V, triangle=m, plot=False)
        # False because we want to plot all 6 on the same figure. True would
        # create individual plots.
        #print(m, [np.abs(v) for v in vectors])
        
        origin = 0 + 0j
        
        for i, v in enumerate(vectors, start=1):
            
            x = v.real
            y = v.imag
            
            ax.quiver(origin.real, origin.imag, x, y,
                      angles='xy', scale_units='xy', scale=1,
                      color=colour, label=m if i == 1 else None)
            
            origin += v
            
        ax.axhline(0, color='black', linewidth=0.8)
        ax.axvline(0, color='black', linewidth=0.8)
    
        ax.set_xlabel("Re($z$)", fontsize=17)
        ax.set_ylabel("Im($z$)", fontsize=17)
        ax.set_title("Unitarity triangles", fontsize=17)
        ax.legend(title="Triangle:", fontsize=17, title_fontsize=17)
        
    #    ax.set_aspect('equal')
     #   ax.grid(True)
        ax.set_xlim(-0.235, 0.235)
        ax.set_ylim(-0.0008, 0.0035)
        
        if save == True:
            fig.savefig("figures/unitarity_triangles.svg", format="svg",
                        bbox_inches="tight")
        
    plt.show()

def unitarity_triangle(theta_12, theta_13, theta_23, delta, legend=True,
                       ghosts=None, save=False, path=None):
    
    parameters = [
    np.atleast_1d(theta_12),
    np.atleast_1d(theta_13),
    np.atleast_1d(theta_23),
    np.atleast_1d(delta)
    ]
    
    theta_12, theta_13, theta_23, delta = np.broadcast_arrays(
        *parameters
    ) # inputs match longest array
    
    if ghosts == True:
        ghosts_delta = np.arange(1, 180, 1)
        np.append(delta, ghosts_delta)
    
    fig, ax = plt.subplots(figsize=(7,6))
    
    results = []
    
    # From PDG2026 global fit (all in degrees):
    theta12_PDG = 13.01
    theta13_PDG = 0.216
    theta23_PDG = 2.40
    delta_PDG = 66.1
    rho_PDG = 0.1576
    eta_PDG = 0.3556
    alpha_PDG = 84.1
    beta_PDG = 22.6
    gamma_PDG = 66.4
    
    ax.plot([0, 1, rho_PDG, 0],
            [0, 0, eta_PDG, 0],
            c="black", lw="1.5", ls="--", label="PDG 2026", zorder=5)
    
    for i, (t12, t13, t23, d) in enumerate(
            zip(theta_12, theta_13, theta_23, delta)
            ):
        
        V, V_mag = ckm.CKM_matrix(t12, t13, t23, d)
        
        z1, z2, z3 = unitarity_relations(V, triangle="column_db",
                                         plot=False, text=False)
        
        # Normalise:
        w1 = z1 / z2 # apex to origin
        w2 = z2 / z2 # origin to (1,0)
        w3 = z3 / z2 # (1,0) to apex

        rho_bar = -w1.real # -w1 to go from origin to apex
        eta_bar = -w1.imag
        
        # Calculate internal angles:
        beta = np.atan2(abs(eta_bar), abs(1 - rho_bar))
        gamma = np.atan2(abs(eta_bar), abs(rho_bar))
        alpha = np.acos((np.abs(w1)**2 + np.abs(w3)**2 - np.abs(w2)**2)
                        /(2 * np.abs(w1) * np.abs(w3)))

        alpha, beta, gamma = np.rad2deg([alpha, beta, gamma])
        
        latex_labels = {
        "delta": r"$\delta$",
        "theta_12": r"$\theta_{12}$",
        "theta_13": r"$\theta_{13}$",
        "theta_23": r"$\theta_{23}$"
        }
        
        # Plot triangle:
        
        ax.plot(
            [0, 1, rho_bar, 0],
            [0, 0, eta_bar, 0],
            marker='o',
            linewidth=1.5,
            label=rf'$\theta_{{12}}={t12:.3f}^\circ,\ \theta_{{13}}={t13:.3f}^\circ,\ \theta_{{23}}={t23:.3f}^\circ,\ \delta={d:.2f}^\circ$'
            )
        
        # Store results:
        results.append({
            'rho_bar': rho_bar,
            'eta_bar': eta_bar,
            'alpha': alpha,
            'beta': beta,
            'gamma': gamma,
        })
    
    ghost_rho = []
    ghost_eta = []
    ghost_radius = []
    ghost_values = []
    
    if ghosts is not None:
    
        # Select which parameter to vary
        if ghosts == "delta":
            ghost_values = np.arange(1, 180, 1)
            fixed_parameters = [
                theta_12[0], theta_13[0], theta_23[0]
            ]
    
        elif ghosts == "theta_12":
            ghost_values = np.arange(10, 16, 0.01)
            fixed_parameters = [
                theta_13[0], theta_23[0], delta[0]
            ]
    
        elif ghosts == "theta_13":
            ghost_values = np.arange(0.05, 0.45, 0.001)
            fixed_parameters = [
                theta_12[0], theta_23[0], delta[0]
            ]
    
        elif ghosts == "theta_23":
            ghost_values = np.arange(1.5, 3.5, 0.005)
            fixed_parameters = [
                theta_12[0], theta_13[0], delta[0]
            ]
    
        else:
            raise ValueError(
                "ghosts must be None, 'delta', 'theta_12', "
                "'theta_13' or 'theta_23'."
            )
    
        for value in ghost_values:
    
            # Construct the CKM parameters for this ghost
            if ghosts == "delta":
                t12, t13, t23, d = (*fixed_parameters, value)
    
            elif ghosts == "theta_12":
                t12, t13, t23, d = (
                    value, fixed_parameters[0],
                    fixed_parameters[1], fixed_parameters[2]
                )
    
            elif ghosts == "theta_13":
                t12, t13, t23, d = (
                    fixed_parameters[0], value,
                    fixed_parameters[1], fixed_parameters[2]
                )
    
            else:  # theta_23
                t12, t13, t23, d = (
                    fixed_parameters[0], fixed_parameters[1],
                    value, fixed_parameters[2]
                )
    
            V, V_mag = ckm.CKM_matrix(t12, t13, t23, d)
    
            z1, z2, z3 = unitarity_relations(
                V, triangle="column_db", plot=False, text=False
            )
    
            w1 = z1 / z2
    
            rho = -w1.real
            eta = -w1.imag
    
            ghost_rho.append(rho)
            ghost_eta.append(eta)
            ghost_radius.append(np.sqrt(rho**2 + eta**2))
    
        # Plot apex positions only
        ax.scatter(
            ghost_rho, ghost_eta,
            color='lightgray',
            s=4,
            alpha=0.5,
            label=f'{latex_labels[ghosts]} varied',
            zorder=2
        )

    ax.axhline(0, color='lightgray', linewidth=0.8, ls='--')
    ax.axvline(0, color='lightgray', linewidth=0.8, ls='--')

    ax.set_xlabel(r'$\mathrm{Re}(z)$', fontsize=17)
    ax.set_ylabel(r'$\mathrm{Im}(z)$', fontsize=17)

    if ghosts is None:
        ax.set_title("Unitarity triangles", fontsize=17)
    else:
        ax.set_title(rf"Varying {latex_labels[ghosts]}", fontsize=17)

    ax.tick_params(axis='both', labelsize=15)
    ax.set_aspect('equal', adjustable='box')

    if legend == True:
        ax.legend(fontsize=9, loc='upper center', bbox_to_anchor=(0.5, -0.35),
                  ncol=1)
    
    if save == True:
        fig.savefig(path, format="svg", bbox_inches="tight")
    
    plt.show()
    
    return results