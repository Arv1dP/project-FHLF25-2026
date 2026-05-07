import matplotlib.pyplot as plt
import calfem.vis_mpl as cfv
import calfem.core as cfc
import numpy as np
from tqdm import tqdm
from plantml import plantml

from model import (
    # Generate mesh
    generate_mesh,
    bdofs_to_edges,
    nodesToEdges,
    apply_convection_conditions,
    apply_neumann_conditions,

    # Boundary markers
    MARKER_BOTTOM,
    MARKER_RIGHT,
    MARKER_TOP,
    MARKER_LEFT,
    MARKER_CIRCLES,

    # Geometry
    THICKNESS,
    RADIUS,

    # Thermal parameters
    k,
    Q,
    QOUT,
    ALPHA_C,
    T_INF,
    T_0,
    RHO,
    C_P,

    # Mechanical parameters
    E,
    V,
    ALPHA
)

# Time dependant functions
Q_MAX = 4e5       # W/m^3
QOUT_MAX = -2000   # W/m^2
T_TOTAL = 600   # 10 minutes = 600 s


def Q_time(t):
    return Q_MAX * np.sin(np.pi * t / T_TOTAL)


def qout_time(t):
    return QOUT_MAX * np.sin(np.pi * t / T_TOTAL)

def plot_results(coord, edof, a):
    cfv.figure(fig_size=(10,10))
    cfv.draw_nodal_values_shaded(a, coord, edof, title="Temperature Distribution")
    cfv.colorbar()
    ind_max = np.argmax(a)
    x_max, y_max = coord[ind_max]
    plt.scatter(x_max, y_max, marker="x")
    plt.show()


def solve_heat_flow(coord, edof, bdofs, dofs, bc, bc_value, k):
    # Define time grid
    h = 1.0     # time step
    time = np.arange(0, T_TOTAL+h, h)

    # Initial condition the whole part has temp. T_0
    a_old = np.ones([np.shape(coord)[0], 1]) * T_0 

    # maximum temprature array with inital temprature
    max_a = [T_0]

    ep = [1, THICKNESS]
    ex, ey = cfc.coordxtr(edof, coord, dofs)
    n_dofs = np.size(dofs)

    K0 = np.zeros([n_dofs, n_dofs])
    C = np.zeros([n_dofs, n_dofs])
    f = np.zeros([n_dofs, 1])
    D = k * np.eye(2)

    for (eltopo, elx, ely) in zip(edof, ex, ey):
        Ce = plantml(elx, ely, C_P * RHO)
        cfc.assem(eltopo, C, Ce)

    C_over_h = C / h

    # Convert boundary DOFs to edges
    #edges = bdofs_to_edges(bdofs)
    edges = nodesToEdges(bdofs, edof)

    Kc = np.zeros_like(K0)
    Fc = np.zeros_like(f)

    # Convection BC (time independant)
    for marker in (MARKER_CIRCLES, MARKER_TOP):
        if marker in edges:
            Kc_i, Fc_i = apply_convection_conditions(coord, edges[marker])
            Kc += Kc_i
            Fc += Fc_i

    for t in tqdm(time[1:], desc="time loop"):
        Q_t = Q_time(t)
        K = K0.copy()
        f.fill(0)
        for (eltopo, elx, ely) in zip(edof, ex, ey):
            Ke, fe = cfc.flw2te(elx, ely, ep, D, eq=Q_t)
            #print(np.shape(fe))
            cfc.assem(eltopo, K, Ke, f, fe)
        
        # Neumann BC
        if MARKER_BOTTOM in edges:
            q_out = qout_time(t)
            Fn = apply_neumann_conditions(coord, edges[MARKER_BOTTOM], q=q_out)
            f += Fn
        
        # Apply convection
        K += Kc
        f += Fc

        K += C_over_h
        f += C_over_h @ a_old 

        a, _ = cfc.solveq(K, f, bc, bc_value)

        if (int(t) % 100 == 0):
            plot_results(coord, edof, a)

        max_a.append(np.max(a))
        a_old = a

    return np.array(max_a), time


if __name__=="__main__":
    coord, edof, dofs, bdofs, bc, bc_value, element_markers = generate_mesh(show_geometry=True, meshsize=0.1)
    
    a, t = solve_heat_flow(coord, edof, bdofs, dofs, bc, bc_value, k)

    plt.plot(t, a)
    plt.show()

    print(np.max(a))