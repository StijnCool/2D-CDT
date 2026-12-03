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


@njit(cache=True)
def flip_is_possible(adjacency, left, right, future, past, v, flip_type):
    ''' 
    Check if a flip move on vertex v is possible. 
    We check existence of the edge v-r[v] and the apex f[r[v]].
    flip_type = 1: r[v]-f[r[v]] is flipped to v-r[f[r[v]]]
    flip_type = 2: v-f[r[v]] is flipped to l[f[r[v]]]-r[v]
    '''
    right_v = right[v]
    apex = future[right_v]
    if flip_type == 1:
        return past[right[apex]] == right_v and adjacency[v, right[apex]] == 0
    else:
        return past[apex] == v and adjacency[left[apex], right_v] == 0


@njit(cache=True)
def apply_flip(adjacency, left, right, future, past, v, flip_type):
    ''' 
    Perform a flip move of flip_type on vertex v. This assumes flip_is_possible returned true. 
    flip_type = 1: r[v]-f[r[v]] is flipped to v-r[f[r[v]]]
    flip_type = 2: v-f[r[v]] is flipped to l[f[r[v]]]-r[v]
    '''
    right_v = right[v]
    apex = future[right_v]
    if flip_type == 1:
        new_apex = right[apex]
        remove_edge(adjacency, right_v, apex)
        add_edge(adjacency, v, new_apex)
        future[right_v] = new_apex
        past[new_apex] = right_v
    else:
        new_apex = left[apex]
        remove_edge(adjacency, v, apex)
        add_edge(adjacency, new_apex, right_v)
        future[right_v] = new_apex
        past[apex] = right_v


@njit(cache=True)
def flip_move(adjacency, time_location, T, left, right, future, past):
    ''' Returns True if flip was performed. '''
    N = adjacency.shape[0]
    v = np.random.randint(N)
    flip_type = 1 + np.random.randint(2)
    if not flip_is_possible(adjacency, left, right, future, past, v, flip_type):
        return False
    apply_flip(adjacency, left, right, future, past, v, flip_type)
    return True


def shift_move(adjacency, time_location, T, left, right, future, past):
    raise NotImplementedError


@njit(cache=True)
def seed(value):
    np.random.seed(value)


@njit(cache=True)
def sweep(adjacency, time_location, T, left, right, future, past, n_moves):
    ''' Do n_moves attempts at performing a move. Returns the number of flips and shifts perfromed. '''
    flips_done = 0
    shifts_done = 0
    for _ in range(n_moves):
        if flip_move(adjacency, time_location, T, left, right, future, past):
            flips_done += 1
    return flips_done, shifts_done