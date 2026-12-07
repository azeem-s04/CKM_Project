import numpy as np

def unitarity(A):
    #from numpy import matrix
    
    if np.shape(A)[0] == np.shape(A)[1]:
        #A_dagger = matrix.getH(A) # Hermitian conjugate of A
        A_dagger = A.conj().T
        
        return np.matmul(A_dagger, A) - np.identity(np.shape(A)[0])
    else:
        raise ValueError("Input must be a square matrix")
        

def unitarity_relations(V, triangle="column_db", residuals=False,
                        text=False, plot=True):
    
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
            
            fig.savefig("figures/column_bd_triangle.svg", format="svg",
                        bbox_inches="tight")

            plt.show()
        
        else:
            pass
        
        return vectors
    
    else:
        raise ValueError("Input must be a 3 x 3 matrix.")

def plot_unitarity_triangles(V):
    import matplotlib.pyplot as plt
    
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
        
        fig.savefig("figures/unitarity_triangles.svg", format="svg",
                    bbox_inches="tight")
        
    plt.show()
        