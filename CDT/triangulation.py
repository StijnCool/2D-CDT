import numpy as np
import moves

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


        ''' Builds the initial configuration. '''
        def _build_flat_torus(self):
            raise NotImplementedError


        ''' Returns an array of length T containing the number of vertices in each time slice. '''
        def spatial_slice_lengths(self):
            raise NotImplementedError


        ''' Check whether the current configuration has the topology of a torus using Euler's characteristic. Might add other consistency checks later. '''
        def check_consistency(self):
            raise NotImplementedError


        ''' Perfoms a single sweep of n_moves moves on the configuration. '''
        def perform_sweep(self, n_moves):
            return moves.sweep(self.adjacency, self.time_location, self.T, n_moves)