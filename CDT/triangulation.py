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


    def _build_flat_torus(self):
        ''' Builds the initial configuration. '''
        raise NotImplementedError


    def spatial_slice_lengths(self):
        ''' Returns an array of length T containing the number of vertices in each time slice. '''
        raise NotImplementedError


    def check_consistency(self):
        ''' Check whether the current configuration has the topology of a torus using Euler's characteristic. Might add other consistency checks later. '''
        raise NotImplementedError


    def perform_sweep(self, n_moves):
        ''' Perfoms a single sweep of n_moves moves on the configuration. '''
        return moves.sweep(self.adjacency, self.time_location, self.T, n_moves)