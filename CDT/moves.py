
''' Sets adjacency[i,j] = adjacency[j,i] = 1. '''
def add_edge(adjacency, i, j):
    raise NotImplementedError


''' Sets adjacency[i,j] = adjacency[j,i] = 0. '''
def remove_edge(adjacency, i, j):
    raise NotImplementedError


''' Returns the neighbours of vertex v in slice t. '''
def neighbours_in_slice(adjacency, time_location, v, t):
    raise NotImplementedError


def common_neighbour_in_slice(adjacency, time_location, x, y, t):
    raise NotImplementedError


def count_degree4(adjacency):
    raise NotImplementedError


def flip_move(adjacency, time_location, T):
    raise NotImplementedError


def shift_move(adjacency, time_location, T):
    raise NotImplementedError


def seed(t):
    raise NotImplementedError


def sweep(adjacency, time_location, T, n_moves):
    raise NotImplementedError