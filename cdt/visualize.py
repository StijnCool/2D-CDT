import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import os
import time
import functools
from scipy.spatial import cKDTree

def timed(function):
    ''' Decorator that prints how long each call of function takes. '''
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = function(*args, **kwargs)
        elapsed_time = time.perf_counter() - start_time
        print(f'{function.__qualname__} took {elapsed_time:.4f} s')
        return result
    return wrapper


def ordered_slices(triangulation):
    ''' Returns a list of the T time slices ordered left to right. '''
    slices = []
    v0 = np.nonzero(triangulation.time_location == 0)[0][0] # find the first vertex slice t=0
    for t in range(triangulation.T):
        slice = [v0]
        current_v = triangulation.right[v0]
        while current_v != v0:
            slice.append(current_v)
            current_v = triangulation.right[current_v]
        slices.append(np.array(slice))
        v0 = triangulation.future[v0]
    return slices


def initial_positions(triangulation, torus_radius_scale = 5):
    ''' Before relaxation we start with the triangulation bent in the shape of a torus with circumference L_t for slice t. '''
    slices = ordered_slices(triangulation)
    slice_lengths = triangulation.spatial_slice_lengths()
    radii = slice_lengths / (2*np.pi)
    R = max(triangulation.T / (2*np.pi), torus_radius_scale * radii.max()) # torus_radius_scale > 1 avoids self-intersection

    positions = np.zeros((triangulation.N, 3))
    for t, slice in enumerate(slices):
        phi = 2*np.pi * t/triangulation.T
        theta = 2*np.pi * np.arange(slice.size)/slice.size
        r = radii[t]
        positions[slice, 0] = (R + r*np.cos(theta)) * np.cos(phi) # x = [R + rcos(theta)]cos(phi)
        positions[slice, 1] = (R + r*np.cos(theta)) * np.sin(phi) # y = [R + rcos(theta)]sin(phi)
        positions[slice, 2] = r*np.sin(theta) # z = rsin(theta)
    return positions


def spring_relaxation(triangulation, starting_positions, number_of_steps=2000, step_size=0.02, spring_strength=1.0, repulsion_strength=0.05, repulsion_cutoff=3.0):
    ''' 
    Uses spring relaxation algorithm to attempt equal edge lengths. 
    Now uses a k-d tree to make physics updates local.
    '''
    positions = starting_positions.copy()
    v1s, v2s = np.nonzero(np.triu(triangulation.adjacency)) # get every edge exactly once by considering only the upper triangle of the adjacency matrix
    for step in range(number_of_steps):
        forces = np.zeros_like(positions)

        # Spring force attraction along edges
        edge_offsets = positions[v2s] - positions[v1s]
        edge_lengths = np.linalg.norm(edge_offsets, axis=1)
        spring_forces = spring_strength * ((edge_lengths - 1.0) / edge_lengths)[:, None] * edge_offsets # F = k (|x| - 1)/|x| * x
        np.add.at(forces, v1s, spring_forces)
        np.add.at(forces, v2s, -spring_forces)

        # 1/r^2 repulsion between vertices
        close_pairs = cKDTree(positions).query_pairs(repulsion_cutoff, output_type='ndarray')
        distance_vectors = positions[close_pairs[:, 0]] - positions[close_pairs[:, 1]]
        squared_distances = (distance_vectors ** 2).sum(axis=1)
        repulsion_forces = repulsion_strength * distance_vectors / squared_distances[:, None] ** 1.5
        np.add.at(forces, close_pairs[:, 0], repulsion_forces)
        np.add.at(forces, close_pairs[:, 1], -repulsion_forces)

        positions += step_size * forces
    return positions


def triangle_list(triangulation):
    ''' Returns the up triangles and the down triangles, each as an (N, 3) array of vertices. '''
    vertices = np.arange(triangulation.N)
    right_neighbours = triangulation.right[vertices]
    up_triangles = np.stack([vertices, right_neighbours, triangulation.future[right_neighbours]], axis=1)
    down_triangles = np.stack([vertices, right_neighbours, triangulation.past[right_neighbours]], axis=1)
    return up_triangles, down_triangles


def export_obj(triangulation, positions, filename):
    '''
    Writes the triangulation as a Wavefront .obj file (plus a .mtl file with the two colours)
    that Blender can import: File > Import > Wavefront (.obj).
    '''
    up_triangles, down_triangles = triangle_list(triangulation)
    # Same orientation for all faces, so Blender computes consistent normals:
    # up triangles are (v, r, apex above), down triangles must be (r, v, apex below)
    down_triangles = down_triangles[:, [1, 0, 2]]

    material_filename = filename[:-4] + '.mtl' if filename.endswith('.obj') else filename + '.mtl'
    with open(material_filename, 'w') as material_file:
        material_file.write('newmtl up\nKd 0.12 0.47 0.71\n')    # blue
        material_file.write('newmtl down\nKd 1.00 0.50 0.05\n')  # orange

    with open(filename, 'w') as obj_file:
        obj_file.write(f'mtllib {os.path.basename(material_filename)}\n')
        for x, y, z in positions:
            obj_file.write(f'v {x:.6f} {y:.6f} {z:.6f}\n')
        for material, triangles in (('up', up_triangles), ('down', down_triangles)):
            obj_file.write(f'usemtl {material}\n')
            for first_vertex, second_vertex, third_vertex in triangles:
                obj_file.write(f'f {first_vertex + 1} {second_vertex + 1} {third_vertex + 1}\n')  # .obj counts from 1


@timed
def plot_triangulation(triangulation, filename=None, do_relaxation=True, obj_filename=None):
    '''
    Plot the triangulation in 3D: up triangles in blue, down triangles in orange.
    With do_relaxation=False the initial positions are shown, otherwise relaxation is applied first.
    '''
    positions = initial_positions(triangulation)
    if do_relaxation:
        positions = spring_relaxation(triangulation, positions)
    if obj_filename is not None:
        export_obj(triangulation, positions, obj_filename)
    up_triangles, down_triangles = triangle_list(triangulation)

    figure = plt.figure(figsize=(8, 8))
    axes = figure.add_subplot(projection='3d')

    all_triangles = np.vstack([up_triangles, down_triangles])
    colours = ['tab:blue'] * len(up_triangles) + ['tab:orange'] * len(down_triangles)
    axes.add_collection3d(Poly3DCollection(positions[all_triangles], facecolors=colours,
                                           edgecolors='black', linewidths=0.3))

    lower_corner, upper_corner = positions.min(axis=0), positions.max(axis=0)
    axes.set_xlim(lower_corner[0], upper_corner[0])
    axes.set_ylim(lower_corner[1], upper_corner[1])
    axes.set_zlim(lower_corner[2], upper_corner[2])
    axes.set_box_aspect(upper_corner - lower_corner)
    axes.set_axis_off()

    if filename is not None:
        figure.savefig(filename, dpi=150, bbox_inches='tight')
    return figure, axes