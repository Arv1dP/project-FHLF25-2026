import matplotlib.pyplot as plt
import calfem.vis_mpl as cfv
import calfem.core as cfc
import numpy as np

from model import (
    # Generate mesh
    generate_mesh,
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
    RHO,
    C_P,

    # Mechanical parameters
    E,
    V,
    ALPHA
)

def solve_heat_flow(coord, edof, bdofs, dofs, bc, bc_value, k):

    ep = [1, THICKNESS]

    print(f"edof: {edof.shape}\ncoord: {coord.shape}")

    ex, ey = cfc.coordxtr(edof, coord, dofs)
    n_dofs = np.size(dofs)

    K = np.zeros([n_dofs, n_dofs])
    f = np.zeros([n_dofs, 1])

    for (eltopo, elx, ely) in zip(edof, ex, ey):
        D = k * np.eye(2)
        Ke, fe = cfc.flw2te(elx, ely, ep, D, eq=Q)
        #print(np.shape(fe))
        cfc.assem(eltopo, K, Ke, f, fe)

    # Convert boundary DOFs to edges
    #edges = bdofs_to_edges(bdofs)
    edges = nodesToEdges(bdofs, edof)

    # Neumann BC
    if MARKER_BOTTOM in edges:
        Fn = apply_neumann_conditions(
                coord,
                edges[MARKER_BOTTOM],
                q=QOUT,
                thickness=THICKNESS
            )
        f += Fn
    
    # Convection BC (applied to multiple geometric markers)
    for marker in (MARKER_TOP, MARKER_CIRCLES):
        if marker in edges:
            Kc_i, Fc_i = apply_convection_conditions(
                coord,
                edges[marker],
                alpha=ALPHA_C,
                T_inf=T_INF,
                thickness=THICKNESS
            )
            K += Kc_i
            f += Fc_i

    a, _ = cfc.solveq(K, f, bc, bc_value)

    return a

def plot_results(coord, edof, a):
    cfv.figure(fig_size=(10,10))
    cfv.draw_nodal_values_shaded(a, coord, edof, title="Temperature Distribution")
    cfv.colorbar()
    ind_max = np.argmax(a)
    x_max, y_max = coord[ind_max]
    plt.scatter(x_max, y_max, marker="x")
    plt.show()

if __name__=="__main__":
    coord, edof, dofs, bdofs, bc, bc_value, element_markers = generate_mesh(show_geometry=True)
    
    a = solve_heat_flow(coord, edof, bdofs, dofs, bc, bc_value, k)

    plot_results(coord, edof, a)

    #print(np.shape(coord))
    #print(np.shape(a))
    #print(np.argmax(a))
    #print(coord[182])

    #print(a[182])

    print(np.max(a), np.min(a))