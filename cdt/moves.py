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
        past[new_apex] = v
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


@njit(cache=True)
def has_degree_four(right, future, past, v):
    ''' 
    Return True if v has degree 4; False otherwise.
    Degree 4 = 2 spatial + 1 future + 1 past i.e. both arcs of v have length 1.
    '''
    return future[v] == future[right[v]] and past[v] == past[right[v]]


@njit(cache=True)
def slice_has_three_verices(right, v):
    ''' 
    Returns True if the slice that v is in has three vertices; False otherwise.
    Slices always have >= 3 vertices, so length 3 is the same as r[r[r[v]]] == v.
    '''
    return right[right[right[v]]] == v


@njit(cache=True)
def apply_shift(adjacency, time_location, left, right, future, past, v, w):
    ''' Deletes w (degree 4, not v or r[v]) and inserts it on the spatial edge v-r[v] '''

    # Delete
    left_w = left[w]
    right_w = right[w]
    remove_edge(adjacency, w, left_w)
    remove_edge(adjacency, w, right_w)
    remove_edge(adjacency, w, future[w])
    remove_edge(adjacency, w, past[w])

    # Stitch 1
    right[left_w] = right_w
    left[right_w] = left_w
    # future[] and past[] never map to a degree 4 vertex i.e. f[u] =/= w =/= p[u] for all u.

    # Add
    right_v = right[v]
    future_apex = future[right_v]
    past_apex = past[right_v]
    remove_edge(adjacency, v, right_v)
    add_edge(adjacency, w, v)
    add_edge(adjacency, w, right_v)
    add_edge(adjacency, w, future_apex)
    add_edge(adjacency, w, past_apex)
    time_location[w] = time_location[v]
    left[w] = v
    right[w] = right_v
    right[v] = w
    left[right_v] = w
    future[w] = future_apex
    past[w] = past_apex

    # Stitch 2
    add_edge(adjacency, left_w, right_w)


@njit(cache=True)
def shift_move(adjacency, time_location, T, left, right, future, past):
    ''' 
    Pick a uniform vertex v (probability 1/N). On the edge v-r[v] we insert a new vertex, so as an intermediate step we have N+1 vertices. Then delete a uniformly chosen degree-4 vertex w (probability 1/n4, n4 = # degree 4). In practice we drawn until we find a degree-4 vertex, so n4 is never computed explicitly. The intermediate traingulation is never built and w is used as the added vertex. To account for the intermediate traingulation we draw w from N+1 vertices that the intermediated triangulation would have; drawing w as the N+1'th vertex does nothing as this as the situation where we add a vertex and immediately delete it.
    Returns True if the triangulation changed; False otherwise.
    '''
    N = adjacency.shape[0]
    v = np.random.randint(N)
    right_v = right[v]
    future_apex = future[right_v]
    past_apex = past[right_v]

    # Redraw until we find a succesfull degree-4 vertex w to delete. There are always >0 degree 4 vertices.
    w = N
    while True:
        w = np.random.randint(N+1)
        if w == N: # The delted vertex is the one we just added.
            return False
        if w != future_apex and w != past_apex and has_degree_four(right, future, past, w):
            break

    if w == v or w == right_v: # This gives the same triangulation.
        return False

    if time_location[w] != time_location[v] and slice_has_three_verices(right, w): # Keep L>=3.
        return False

    apply_shift(adjacency, time_location, left, right, future, past, v, w)
    return True


@njit(cache=True)
def seed(value):
    np.random.seed(value)


@njit(cache=True)
def sweep(adjacency, time_location, T, left, right, future, past, n_moves, shift_fraction=0.5):
    ''' Do n_moves attempts at performing a move. Returns the number of flips and shifts perfromed. '''
    flips_done = 0
    shifts_done = 0
    for _ in range(n_moves):
        if np.random.random() < shift_fraction:
            if shift_move(adjacency, time_location, T, left, right, future, past):
                shifts_done += 1
        else:
            if flip_move(adjacency, time_location, T, left, right, future, past):
                flips_done += 1
    return flips_done, shifts_done