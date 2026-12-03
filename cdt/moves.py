import numpy as np
from numba import njit


@njit(cache=True)
def add_edge(adjacency, i, j):
    ''' Sets adjacency[i,j] = adjacency[j,i] = 1. '''
    adjacency[i,j] = 1
    adjacency[j,i] = 1


@njit(cache=True)
def remove_edge(adjacency, i, j):
    ''' Sets adjacency[i,j] = adjacency[j,i] = 0. '''
    adjacency[i,j] = 0
    adjacency[j,i] = 0


# def neighbours_in_slice(adjacency, time_location, v, t):
#     ''' Returns the neighbours of vertex v in slice t. '''
#     raise NotImplementedError


# def count_degree4(adjacency):
#     ''' Returns the number of degree 4 vertices. '''
#     raise NotImplementedError


@njit(cache=True)
def flip_is_possible(adjacency, left, right, future, past, v, flip_type):
    ''' 
    Check if a flip move on vertex v is possible. 
    We check existence of the edge v-r[v] and the apex f[r[v]].
    flip_type = 1: r[v]-f[r[v]] is flipped to v-r[f[r[v]]]
    flip_type = 2: v-f[r[v]] is flipped to l[f[r[v]]]-r[v]
    '''
    raise NotImplementedError


@njit(cache=True)
def apply_flip(adjacency, left, right, future, past, v, flip_type):
    ''' 
    Perform a flip move of flip_type on vertex v. This assumes flip_is_possible returned true. 
    flip_type = 1: r[v]-f[r[v]] is flipped to v-r[f[r[v]]]
    flip_type = 2: v-f[r[v]] is flipped to l[f[r[v]]]-r[v]
    '''
    raise NotImplementedError


@njit(cache=True)
def flip_move(adjacency, time_location, T):
    raise NotImplementedError


def shift_move(adjacency, time_location, T):
    raise NotImplementedError


@njit(cache=True)
def seed(value):
    np.random.seed(value)


@njit(cache=True)
def sweep(adjacency, time_location, T, left, right, future, past, n_moves):
    raise NotImplementedError