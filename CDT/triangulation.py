import numpy as np
from . import moves

class Triangulation:
    def __init__(self, N, T):
        # N vertices, T time slices
        self.N, self.T = N, T

        # Make sure initials have the right format
        if self.T < 3:
            raise ValueError('T >= 3 is required.')
        if self.N % self.T != 0:
            raise ValueError('N must be divisible by T.')
        if self.N < 3 * self.T:
            raise ValueError('N/T >= 3 is required.')

        # Initialize adjacency matrix and time location array
        self.adjacency = np.zeros((N,N), dtype=np.uint8)
        self.time_location = np.zeros(N, dtype=np.int64)
        self._build_flat_torus()


    def _build_flat_torus(self):
        ''' 
        Builds the initial configuration.
        Each spatial slice has L = N/T vertices.
        The i'th vertex in slice t gets the label v = t * L + i.
        '''
        L = self.N // self.T
        self.time_location[:] = np.floor_divide(np.arange(self.N), L) # time_location[v] = v // L
        for v in np.arange(self.N):
            t = v // L
            i = v-t*L
            moves.add_edge(self.adjacency, v, t*L + (i+1) % L) # Forward spatial neighbour (t, i+1)
            moves.add_edge(self.adjacency, v, ((t+1) % self.T)*L + i) # Forward temporal neighbour (t+1, i)
            moves.add_edge(self.adjacency, v, ((t+1) % self.T)*L + (i+1) % L) # Forward spatiotemporal neighbour (t+1, i+1)
        raise NotImplementedError


    def spatial_slice_lengths(self):
        ''' Returns an array of length T containing the number of vertices in each time slice. '''
        return np.bincount(self.time_location, minlength=self.T) # minlength=self.T ensures that we can detect if a slice ever ended up empty


    def check_consistency(self):
        ''' Check whether the current configuration is free of inconsitencies. '''

        # Adjacency matrix: 0/1 entries, symmetric, no self-loops
        if self.adjacency.max() > 1:
            first_vertex, second_vertex = np.unravel_index(np.argmax(self.adjacency), self.adjacency.shape)
            raise AssertionError(f'Multi-edge between {first_vertex} and {second_vertex}.')
        if not np.array_equal(self.adjacency, self.adjacency.T):
            first_vertex, second_vertex = np.argwhere(self.adjacency != self.adjacency.T)[0]
            raise AssertionError(f'Asymmetric: Adjacency[{first_vertex},{second_vertex}] = {self.adjacency[first_vertex, second_vertex]} but adjacency[{second_vertex},{first_vertex}] = {self.adjacency[second_vertex, first_vertex]}.')
        if np.any(np.diag(self.adjacency)):
            vertex = int(np.argmax(np.diag(self.adjacency)))
            raise AssertionError(f'Vertex {vertex} is connected to itself.')

        # Time slices: values in range, every slice long has at least 3 vertices, vertices in slices sum to N
        if self.time_location.min() < 0 or self.time_location.max() >= self.T:
            raise AssertionError(f'time_location has values outside 0,...,{self.T-1}.')
        slice_lengths = self.spatial_slice_lengths()
        if slice_lengths.min() < 3:
            shortest_slice = int(np.argmin(slice_lengths))
            raise AssertionError(f'Slice {shortest_slice} has length {slice_lengths[shortest_slice]} < 3.')
        if slice_lengths.sum() != self.N:
            raise AssertionError(f'Slice lengths sum to {slice_lengths.sum()}, not N = {self.N}.')

        # Euler characteristic of the torus: V - E + F = 0 with F = 2E/3, i.e. E = 3N
        number_of_edges = int(self.adjacency.sum()) // 2
        if number_of_edges != 3 * self.N:
            raise AssertionError(f'Euler characteristic not 0: {number_of_edges} edges, expected 3N = {3*self.N}.')


    def perform_sweep(self, n_moves):
        ''' Perfoms a single sweep of n_moves moves on the configuration. '''
        return moves.sweep(self.adjacency, self.time_location, self.T, n_moves)