import h5py
import numpy as np
from . import moves
from .triangulation import Triangulation


def rebuild_adjacency(triangulation):
    ''' Rebuild the adjacency matrix using right[] and future[]. '''
    triangulation.adjacency[:, :] = 0
    for v in range(triangulation.N):
        future_neighbour_v = triangulation.future[v]
        moves.add_edge(triangulation.adjacency, v, triangulation.right[v]) # add spatial edge v-r[v]
        moves.add_edge(triangulation.adjacency, v, future_neighbour_v) # add temporal edge v-f[v]
        while future_neighbour_v != triangulation.future[triangulation.right[v]]: # add future arc v-{f[v],r[f[v]],r[r[f[v]]],...,f[r[v]]}
            future_neighbour_v = triangulation.right[future_neighbour_v]
            moves.add_edge(triangulation.adjacency, v, future_neighbour_v)


def save_triangulation(file, triangulation, group_name='triangulation'):
    ''' Store the triangulation in an h5py file. The adjacency matrix does not have to stored. '''
    group = file.create_group(group_name)
    group.attrs['N'] = triangulation.N
    group.attrs['T'] = triangulation.T
    for label in ['time_location', 'left', 'right', 'future', 'past']:
        group.create_dataset(label, data=getattr(triangulation, label))


def load_triangulation(file, group_name='triangulation'):
    ''' Read a triangulation file and rebuild its adjacency matrix. '''
    group = file[group_name]
    triangulation = Triangulation(int(group.attrs['N']), int(group.attrs['T']))
    for label in ['time_location', 'left', 'right', 'future', 'past']:
        getattr(triangulation, label)[:] = group[label][:]
    rebuild_adjacency(triangulation)
    triangulation.check_consistency()
    return triangulation

