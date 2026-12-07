import matplotlib.pyplot as plt
from cdt import Triangulation
from cdt import moves
from cdt.visualize import plot_triangulation

T = 48
N = T**2
number_of_sweeps = 10000   # one sweep = N move attempts
random_seed = 1

triangulation = Triangulation(N, T)
moves.seed(random_seed)

total_flips = 0
total_shifts = 0
for sweep_number in range(number_of_sweeps):
    flips_done, shifts_done = triangulation.perform_sweep(N)
    total_flips += flips_done
    total_shifts += shifts_done
triangulation.check_consistency()

print(f'{number_of_sweeps} sweeps: {total_flips} flips and {total_shifts} shifts out of {number_of_sweeps * N} attempts.')
print(f'Slice lengths: {triangulation.spatial_slice_lengths()}')

plot_triangulation(triangulation, filename='after_sweeps_initial.png', do_relaxation=False)
plot_triangulation(triangulation, filename='after_sweeps_relaxed.png', do_relaxation=True, obj_filename='after_sweeps_relaxed.obj')
plt.show()

# run with python -m tests.plot_after_sweeps