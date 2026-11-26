

def add_edge(adjacency, i, j):
    ''' Sets adjacency[i,j] = adjacency[j,i] = 1. '''
    adjacency[i,j] = 1
    adjacency[j,i] = 1


def remove_edge(adjacency, i, j):
    ''' Sets adjacency[i,j] = adjacency[j,i] = 0. '''
    adjacency[i,j] = 0
    adjacency[j,i] = 0


def neighbours_in_slice(adjacency, time_location, v, t):
    ''' Returns the neighbours of vertex v in slice t. '''
    raise NotImplementedError


def common_neighbour_in_slice(adjacency, time_location, x, y, t):
    ''' Returns the vertex in slice t that is adjacent to x and y simultaneously. '''
    raise NotImplementedError


def count_degree4(adjacency):
    ''' Returns the number of degree 4 vertices. '''
    raise NotImplementedError


def flip_move(adjacency, time_location, T):
    raise NotImplementedError


def shift_move(adjacency, time_location, T):
    raise NotImplementedError


def seed(t):
    raise NotImplementedError


def sweep(adjacency, time_location, T, n_moves):
    raise NotImplementedError