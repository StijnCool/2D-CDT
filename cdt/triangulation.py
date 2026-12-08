import numpy as np
from . import moves


class Triangulation:
    def __init__(self, N, T):
        ''' Triangulation with N vertices and T time slices. '''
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

        '''
        We need four additional arrays to resolve conflicts of the following form:
            Consider the following part of the flat torus with L=3:
            -3---4---5-
            /|  /|  /|
             | / | / |
             |/  |/  |/
            -0---1---2-
            Now perform a flip move that removes the edge 1-4 and adds the edge 0-5:
            -3---4---5-
            /|  /  '/|
             | / * / |
             |/.  /  |/
            -0---1---2-
            The adjacency matrix tells us that the subgraph {2,0,3,5} is fully connected.
            We have no a priori way to tell if 2-0-3 is the triangle or if it is 2-0-5.
            To determine that 2-0-3 is the right choice we keep track of the future, past, left, and right neighbours of each vertex.
            Before the flip future[{0,1,2}] = {3,4,5}. After the flip future[{0,1,2}] = {3,5,5}.
            The apex of the up traingle starting at 2 is uniquely determined as future[right[2]] = future[0] = 3 => triangle 2-0-3.
            For the down triangle starting at 5 we resolve past[right[5]] = past[3] = 2 => triangle 5-3-2.
        '''
        self.left = np.zeros(N, dtype=np.int64)
        self.right = np.zeros(N, dtype=np.int64)
        self.future = np.zeros(N, dtype=np.int64)
        self.past = np.zeros(N, dtype=np.int64)

        self._build_flat_torus()


    def _build_flat_torus(self):
        ''' 
        Builds the initial configuration.
        Each spatial slice has L = N/T vertices.
        The i'th vertex in slice t gets the label v = t * L + i.
        '''
        L = self.N // self.T
        self.time_location[:] = np.arange(self.N) // L # time_location[v] = v // L

        # Create initial triangulation
        for v in np.arange(self.N):
            t = v // L
            i = v-t*L
            moves.add_edge(self.adjacency, v, t*L + (i+1) % L) # Forward spatial neighbour (t, i+1)
            moves.add_edge(self.adjacency, v, ((t+1) % self.T)*L + i) # Forward temporal neighbour (t+1, i)
            moves.add_edge(self.adjacency, v, ((t+1) % self.T)*L + (i+1) % L) # Forward spatiotemporal neighbour (t+1, i+1)
            self.right[v] = t*L + (i+1) % L
            self.left[v] = t*L + (i-1) % L
            self.future[v] = ((t+1) % self.T)*L + i
            self.past[v] = ((t-1) % self.T)*L + (i-1) % L

        # Checkerboard pattern to start with degree 4 vertices
        for v in np.arange(self.N):
            t = v // L
            i = v - t*L
            if (i + t) % 2 == 1 and moves.flip_is_possible(self.adjacency, self.left, self.right, self.future, self.past, v, 2):
                moves.apply_flip(self.adjacency, self.left, self.right, self.future, self.past, v, 2)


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

        # left[right[v]] = right[left[v]] = v, left[v] and right[v] are in the same slice same slice as v, there are edges between left[v], v, and right[v]
        for vertex in range(self.N):
            right_neighbour = self.right[vertex]
            if self.left[right_neighbour] != vertex:
                raise AssertionError(f'left[right[{vertex}]] = {self.left[right_neighbour]}, expected {vertex}.')
            if self.time_location[right_neighbour] != self.time_location[vertex]:
                raise AssertionError(f'Right neighbour {right_neighbour} of vertex {vertex} is in a different slice.')
            if self.adjacency[vertex, right_neighbour] != 1:
                raise AssertionError(f'Vertex {vertex} and its right neighbour {right_neighbour} are not connected.')

        # Every slice is one single cycle: walking right from any vertex returns after exactly L_t steps
        for time_slice in range(self.T):
            start_vertex = np.nonzero(self.time_location == time_slice)[0][0]
            current_vertex = self.right[start_vertex]
            number_of_steps = 1
            while current_vertex != start_vertex:
                current_vertex = self.right[current_vertex]
                number_of_steps += 1
                if number_of_steps > slice_lengths[time_slice]:
                    break
            if number_of_steps != slice_lengths[time_slice]:
                raise AssertionError(f'Slice {time_slice} is not a single cycle of length {slice_lengths[time_slice]}.')

        # Walking from future[v] to future[right[v]] must visit exactly the future neighbours of v
        for vertex in range(self.N):
            arc_lengths = []
            for first_in_arc, time_offset, direction in ((self.future, 1, 'future'), (self.past, -1, 'past')):
                neighbour_slice = (self.time_location[vertex] + time_offset) % self.T
                arc_start = first_in_arc[vertex]
                arc_end = first_in_arc[self.right[vertex]]
                if self.time_location[arc_start] != neighbour_slice or self.time_location[arc_end] != neighbour_slice:
                    raise AssertionError(f'The {direction} arc of vertex {vertex} does not lie in slice {neighbour_slice}.')

                arc = [arc_start]
                while arc[-1] != arc_end:
                    arc.append(self.right[arc[-1]])
                    if len(arc) > slice_lengths[neighbour_slice]:
                        raise AssertionError(f'The {direction} arc of vertex {vertex} never reaches its end vertex {arc_end}.')

                neighbours_in_adjacency = [neighbour for neighbour in np.nonzero(self.adjacency[vertex])[0]
                                           if self.time_location[neighbour] == neighbour_slice]
                if sorted(arc) != sorted(neighbours_in_adjacency):
                    raise AssertionError(f'The {direction} arc of vertex {vertex} is {arc}, but adjacency gives {sorted(neighbours_in_adjacency)}.')
                arc_lengths.append(len(arc))

            # Degree = 2 spatial + future arc + past arc, so no edge skips a slice
            degree = int(self.adjacency[vertex].sum())
            if degree != 2 + arc_lengths[0] + arc_lengths[1]:
                raise AssertionError(f'Vertex {vertex} has degree {degree} =/= 2 spatial + {arc_lengths[0]} future + {arc_lengths[1]} past neighbours.')

        # Euler characteristic of the torus: V - E + F = 0 with F = 2E/3, i.e. E = 3N
        number_of_edges = int(self.adjacency.sum()) // 2
        if number_of_edges != 3 * self.N:
            raise AssertionError(f'Euler characteristic not 0: {number_of_edges} edges, expected 3N = {3*self.N}.')


    def perform_sweep(self, n_moves, shift_fraction=0.5):
        ''' Perfoms a single sweep of n_moves moves on the configuration. '''
        return moves.sweep(self.adjacency, self.time_location, self.T, self.left, self.right, self.future, self.past, n_moves, shift_fraction)