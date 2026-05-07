import calfem.geometry as cfg
import calfem.mesh as cfm
import calfem.utils as cfu
import calfem.vis_mpl as cfv

import matplotlib.pyplot as plt
import numpy as np

import matplotlib as mpl

mpl.use('TkAgg')

# Boundary markers
MARKER_BOTTOM = 0            # Lower Boundry (neumann) q_n = q_out
MARKER_RIGHT = 1             # Symmetric thermal boundry, mechanical boundry p1
MARKER_TOP = 2               # Convective boundary (α=50, T∞=293)
MARKER_LEFT = 3              # Symmetric thermal boundry q_n = 0
MARKER_CIRCLES = 4           # Convective boundaries (α=50, T∞=293)

ALPHA_C = 50                  # W/m²K
T_INF = 293                   # K
T_0 = 293                     # K  
THICKNESS = 1.0               # m
QOUT = -2000                  # W/m²
Q = 400_000                   # W/m³

RADIUS = 0.002

E = 30                       # GPa
V = 0.3                      # [-]   
ALPHA = 8e-8                 # 1/K
RHO = 1500                   # kg/m³
C_P = 800                    # J/kgK       
k = 2.0                      # W/mK

def generate_mesh(show_geometry=True, meshsize=0.01, dofs_per_node=1):

    # Mesh settings
    el_sizef, el_type, dofs_pn = meshsize, 2, dofs_per_node  # finer mesh
    mesh_dir = "./"

    g = cfg.geometry()

    # Quadrelateral
    g.point([0, 0], 0)
    g.point([0.01, 0], 1)
    g.point([0.01, 0.046], 2)
    g.point([0, 0.046], 3)

    g.spline([0, 1], 1, marker=MARKER_BOTTOM)
    g.spline([1, 2], 2, marker=MARKER_RIGHT)
    g.spline([2, 3], 3, marker=MARKER_TOP)
    g.spline([3, 0], 4, marker=MARKER_LEFT)

    # circle centers
    g.point([0.004,0.008], 4) # Circle 1
    g.point([0.006,0.018], 5) # Circle 2
    g.point([0.004,0.028], 6) # Circle 3
    g.point([0.006,0.038], 7) # Circle 4

    # Circle 1
    g.point([0.004 + RADIUS, 0.008], 8)
    g.point([0.004, 0.008 + RADIUS], 9)
    g.point([0.004 - RADIUS, 0.008], 10)
    g.point([0.004, 0.008 - RADIUS], 11)

    g.circle([8, 4, 9],   5, marker=MARKER_CIRCLES)
    g.circle([9, 4, 10],  6, marker=MARKER_CIRCLES)
    g.circle([10, 4, 11], 7, marker=MARKER_CIRCLES)
    g.circle([11, 4, 8],  8, marker=MARKER_CIRCLES)

    # Circle 2
    g.point([0.006 + RADIUS, 0.018], 12)
    g.point([0.006, 0.018 + RADIUS], 13)
    g.point([0.006 - RADIUS, 0.018], 14)
    g.point([0.006, 0.018 - RADIUS], 15)

    g.circle([12, 5, 13], 9,  marker=MARKER_CIRCLES)
    g.circle([13, 5, 14], 10, marker=MARKER_CIRCLES)
    g.circle([14, 5, 15], 11, marker=MARKER_CIRCLES)
    g.circle([15, 5, 12], 12, marker=MARKER_CIRCLES)

    # Circle 3
    g.point([0.004 + RADIUS, 0.028], 16)
    g.point([0.004, 0.028 + RADIUS], 17)
    g.point([0.004 - RADIUS, 0.028], 18)
    g.point([0.004, 0.028 - RADIUS], 19)

    g.circle([16, 6, 17], 13, marker=MARKER_CIRCLES)
    g.circle([17, 6, 18], 14, marker=MARKER_CIRCLES)
    g.circle([18, 6, 19], 15, marker=MARKER_CIRCLES)
    g.circle([19, 6, 16], 16, marker=MARKER_CIRCLES)

    # Circle 4
    g.point([0.006 + RADIUS, 0.038], 20)
    g.point([0.006, 0.038 + RADIUS], 21)
    g.point([0.006 - RADIUS, 0.038], 22)
    g.point([0.006, 0.038 - RADIUS], 23)

    g.circle([20, 7, 21], 17, marker=MARKER_CIRCLES)
    g.circle([21, 7, 22], 18, marker=MARKER_CIRCLES)
    g.circle([22, 7, 23], 19, marker=MARKER_CIRCLES)
    g.circle([23, 7, 20], 20, marker=MARKER_CIRCLES)
    
    # Surface
    g.surface([1,2,3,4], [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]])

    # Generate mesh
    mesh = cfm.GmshMeshGenerator(g, mesh_dir=mesh_dir)
    mesh.el_size_factor = el_sizef
    mesh.el_type = el_type
    mesh.dofs_per_node = dofs_pn
    coord, edof, dofs, bdofs, element_markers = mesh.create()

    if show_geometry:
        plt.subplots(figsize=(10, 10))
        cfv.draw_geometry(g, label_curves=True, title="Structural batteries Geometry")
        cfv.draw_mesh(coords=coord, edof=edof, dofs_per_node=mesh.dofs_per_node, el_type=mesh.el_type, filled=True)
        plt.show()

    # Boundary conditions
    bc, bc_value = np.array([], 'i'), np.array([], 'f')

    return coord, edof, dofs, bdofs, bc, bc_value, element_markers

# def bdofs_to_edges(bdofs):
#     """
#     Converts bdofs (boundary DOFs per marker) to a dictionary of node pairs (edges) per marker.

#     Parameters:
#     - bdofs: dict {marker: list of dofs}

#     Returns:
#     - edges: dict {marker: list of [node1, node2] pairs}
#     """
#     edges = {}

#     for marker, dof_list in bdofs.items():
#         edges[marker] = []

#         # Sort nodes along boundary
#         nodes = list(dof_list)

#         # Pair consecutive nodes
#         for i in range(len(nodes)-1):
#             n1 = nodes[i]
#             n2 = nodes[i+1]

#             if n1 != n2:
#                 edges[marker].append([n1, n2])

#     return edges

def nodesToEdges(nodes: dict, enod: np.array) -> dict:
    """ Returns a list of edges given nodes

    Args :
    nodes (np.array): nodes on boundary
    enod (np.array): element connectivity matrix

    Returns :
    list : edges on boundary
    """
    # Initialize edges dict
    edges = {}
    for key in nodes.keys():
        edges[key] = []

    for con in zip(enod):
        for key in nodes.keys():
            I = np.intersect1d(con, nodes[key])
            if len(I) == 2:
                edges[key].append(I)
    return edges


def apply_convection_conditions(coord, edge_list, alpha=ALPHA_C, T_inf=T_INF, thickness=THICKNESS):
    """
    Assemble convection contributions to global stiffness matrix and load vector
    for a given boundary marker (e.g., MARKER_CONVECTION).
    """
    n_dofs = coord.shape[0]
    Kc = np.zeros((n_dofs, n_dofs))
    Fc = np.zeros((n_dofs, 1))

    for n1, n2 in edge_list:
        # Euclidian distance between two nodes
        L = np.linalg.norm(coord[n2-1] - coord[n1-1])

        ke = alpha * thickness * L / 6.0 * np.array([[2, 1], [1, 2]])
        fe = alpha * thickness * L / 2.0 * T_inf * np.array([[1], [1]])

        for i, ni in enumerate([n1, n2]):
            Fc[ni-1] += fe[i]
            for j, nj in enumerate([n1, n2]):
                Kc[ni-1, nj-1] += ke[i, j]

    return Kc, Fc

def apply_neumann_conditions(coord, edge_list, q=QOUT, thickness=THICKNESS):
    """
    Assemble Neumann (heat flux) contributions to global load vector.
    """
    n_dofs = coord.shape[0]
    Fn = np.zeros((n_dofs, 1))

    for n1, n2 in edge_list:
        # Euclidian distance between two nodes
        L = np.linalg.norm(coord[n2-1] - coord[n1-1])

        fe = q * thickness * L / 2.0 * np.array([[1.0], [1.0]])

        for i, ni in enumerate([n1, n2]):
            Fn[ni-1] += fe[i, 0]

    return Fn

def apply_neumann_conditions_mech(coord, edge_list, traction, thickness=THICKNESS):
    """
    Assemble Neumann (heat flux) contributions to global load vector.
    """
    n_dofs = coord.shape[0]*2
    Fn = np.zeros((n_dofs, 1))

    for n1, n2 in edge_list:
        # Euclidian distance between two nodes
        L = np.linalg.norm(coord[n2-1] - coord[n1-1])

        # Traction = [preasure_x, preasure_y] 
        tx, ty = traction
        fe = thickness * L / 2.0 * np.array([[tx], [ty], [tx], [ty]])

        for i, ni in enumerate([n1, n2]):
            Fn[ni-1] += fe[i, 0]

    return Fn

if __name__=="__main__":
    coord, edof, dofs, bdofs, bc, bc_value, element_markers = generate_mesh(show_geometry=True, meshsize=0.1)
    edges = nodesToEdges(bdofs, edof)
    print(edges[MARKER_BOTTOM])