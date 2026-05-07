from stat_sol import *
from model import apply_neumann_conditions_mech

P2 = -10e7

def tri_B_matrix(ex, ey):
    x1, x2, x3 = ex
    y1, y2, y3 = ey

    A_signed = 0.5 * np.linalg.det(np.array([
        [1, x1, y1],
        [1, x2, y2],
        [1, x3, y3]
    ]))

    A = abs(A_signed)

    b = np.array([y2 - y3, y3 - y1, y1 - y2])
    c = np.array([x3 - x2, x1 - x3, x2 - x1])

    B = 1 / (2 * A_signed) * np.array([
        [b[0], 0,    b[1], 0,    b[2], 0],
        [0,    c[0], 0,    c[1], 0,    c[2]],
        [c[0], b[0], c[1], b[1], c[2], b[2]]
    ])

    return B, A

def solve_mechanical_displacement(coord, edof_mech, bdofs, dofs, bc, bc_value, k, T, edof_heat):
    ptype = 2 # plane strain
    ep = [ptype, THICKNESS]

    D = cfc.hooke(ptype, E, V)
    D2 = D[np.ix_([0, 1, 3], [0, 1, 3])]

    print(f"edof_mech: {edof_mech.shape}\ncoord: {coord.shape}")
    ex, ey = cfc.coordxtr(edof_mech, coord, dofs)
    n_dofs = np.size(dofs)

    K = np.zeros((n_dofs, n_dofs))
    f = np.zeros((n_dofs, 1))
    print(f"f.shape: {f.shape}")
    for idx, (eltopo, elx, ely) in enumerate(zip(edof_mech, ex, ey)):
        Ke = cfc.plante(elx, ely, ep, D)

        B, A = tri_B_matrix(elx, ely)

        heat_nodes = edof_heat[idx, :] - 1   # convert CALFEM 1-based -> Python 0-based
        T_nodes = T[heat_nodes]
        T_el = np.mean(T_nodes)
        dT = T_el-T_INF

        eps_th = ALPHA * dT * np.array([[1],
                                        [1],
                                        [0]])

        #print(f"Sizes: \nB: {B.shape}\nD: {D2.shape}\neps_th: {eps_th.shape}")
        fe_th = A * THICKNESS * B.T @ D2 @ eps_th

        cfc.assem(eltopo, K, Ke, f, fe_th)

    edges = nodesToEdges(bdofs, edof_mech)

    bot_edges = edges[MARKER_BOTTOM]

    bot_traction = (0, P2)
    right_traction = None

    F = apply_neumann_conditions_mech(coord, bot_edges, bot_traction)
    print(f.shape)
    print(F.shape)
    f += F
    u, _ = cfc.solveq(K, f, bc, bc_value)

    return u


if __name__ == "__main__":
    coord, edof_heat, dofs, bdofs, bc, bc_value, element_markers = generate_mesh(show_geometry=False)
    
    a = solve_heat_flow(coord, edof_heat, bdofs, dofs, bc, bc_value, k)

    coord_mech, edof_mech, dofs_mech, bdofs_mech, bc_mech, bc_value_mech, element_markers = generate_mesh(show_geometry=False, dofs_per_node=2)
    u = solve_mechanical_displacement(coord_mech, edof_mech, dofs_mech, bdofs_mech, bc_mech, bc_value_mech, k, a, edof_heat)
    
    cfv.figure(fig_size=(10,10))
    cfv.draw_displacements(a, coord, edof_mech, 2, 2, draw_undisplaced_mesh=True, title="Example 06 - Displacements")


