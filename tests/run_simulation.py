import argparse
import os
import time
import h5py
import numpy as np
from cdt import Triangulation
from cdt import moves
from cdt.io import save_triangulation, load_triangulation
from cdt.stats import sample_autocovariance, find_autocorrelation_time, slowest_fourier_mode


# Create the parser through which the input arguments are collected.
parser = argparse.ArgumentParser(description='Run 2D CDT on the torus and store the slice lengths L_t after every measurement.')
parser.add_argument('--N', type=int, required=True, help='number of vertices')
parser.add_argument('--T', type=int, required=True, help='number of time slices')
parser.add_argument('--equilibration_factor', type=int, default=20, help='number of equilibration measurements = equilibration_factor * tau')
parser.add_argument('--independent_measurements', type=int, default=500, help='usable measurements after equilibration, in units of tau')
parser.add_argument('--block_size', type=int, default=1000, help='number of measurements between recalculating and checking tau')
parser.add_argument('--sweeps_per_measurement', type=int, default=1)
parser.add_argument('--shift_fraction', type=float, default=0.5, help='probability that an attempted move is a shift insteda of a flip')
parser.add_argument('--seed', type=int, default=1)
parser.add_argument('--output', type=str, required=True, help='path of the .h5 output file')
parser.add_argument('--resume', action='store_true', help='continue from the checkpoint in the output file if it exists')
arguments = parser.parse_args()


def write_output(is_finished):
    ''' Write everything to the output file. Written to a temporary file first, so a job killed while writing never corrupts the previous checkpoint. '''
    temporary_path = arguments.output + '.tmp'
    with h5py.File(temporary_path, 'w') as file:
        for label, value in vars(arguments).items(): # write parser arguments to output file
            file.attrs[label] = value
        file.attrs['is_finished'] = is_finished
        file.attrs['tau_sweeps'] = tau * arguments.sweeps_per_measurement
        file.attrs['equilibration_measurements'] = equilibration_measurements # analysis uses slice_lengths[equilibration_measurements:]
        file.attrs['total_flips'] = total_flips
        file.attrs['total_shifts'] = total_shifts
        file.attrs['seconds'] = seconds
        file.create_dataset('slice_lengths', data=np.array(slice_lengths, dtype=np.int32)) # all measurements including the equilibration
        save_triangulation(file, triangulation)
    os.replace(temporary_path, arguments.output) # replace old file


if arguments.resume and os.path.exists(arguments.output): # Resume
    with h5py.File(arguments.output, 'r') as file:
        if file.attrs['is_finished']:
            raise SystemExit('This run is already finished.')
        triangulation = load_triangulation(file)
        slice_lengths = list(file['slice_lengths'][:])
        tau = int(file.attrs['tau_sweeps']) // arguments.sweeps_per_measurement
        total_flips = int(file.attrs['total_flips'])
        total_shifts = int(file.attrs['total_shifts'])
        seconds = float(file.attrs['seconds'])
    print(f'Resuming after {len(slice_lengths)} measurements.', flush=True)
else: # Initialization
    triangulation = Triangulation(arguments.N, arguments.T)
    slice_lengths = []
    tau = 0
    total_flips = 0
    total_shifts = 0
    seconds = 0.0
fourier_modes = [slowest_fourier_mode(lengths) for lengths in slice_lengths]
start_time = time.time() - seconds

'''
We measure L_t throughout equilibriation to determine when equilibration is sufficient.
Tau is estimated every block_size measurements using the 1/e criterion on the second half of everything measured so far.
The first (equilibration_factor * tau) measurements count as equilibriation.
We stop the simulation when:
    (1) (equilibration_factor * tau) is less then half of the measurements, so the second half of the measurements is equilibriated, which is what tau is calculated from, so this value of tau is to be trusted.
    AND
    (2) the number of measurements is at least (number_of_measurements measurements + independent_measurements * tau).
As observables to base tau on we can use one of the Fourier modes L_k of L_t:
    L_k = Σ_t L_t · e^(2πi k t / T), k = 0, 1, …, T-1
    k=0 : Σ_t L_t = N, the total volume, fixed.
    k=1,2,3,... : One, tho, three, ... bumps. Measure shape on shorter and shorter time scales.
    k and T-k carry the same information since they are complex conugates; so only k=1,...,T/2 matter
The phase of L_k tells where in time the bump sits, on the torus this is non-physical due to periodicity. Thus, we look at |L_k|. The amplitude |L_k| ~ 1/k and tau ~ 1/k^2, thus equilibriating k=1 takes the longest. This makes sense since creating a long wavelength imbalance takes the most moves. Thus we base tau on |L_{k=1}|.
'''
while True:
    # Do a block of measurements and calculate tau afterwards.
    # Re-seed in case of a resume.
    block_number = len(slice_lengths) // arguments.block_size
    moves.seed(int(np.random.SeedSequence([arguments.seed, block_number]).generate_state(1)[0])) # voodoo numpy random seed black magic sorcery (I checked empirically that it works)
    for measurement in range(arguments.block_size):
        for sweep_number in range(arguments.sweeps_per_measurement):
            flips_done, shifts_done = triangulation.perform_sweep(triangulation.N, arguments.shift_fraction)
            total_flips += flips_done
            total_shifts += shifts_done
        slice_lengths.append(triangulation.spatial_slice_lengths())
        fourier_modes.append(slowest_fourier_mode(slice_lengths[-1]))
    number_measured = len(slice_lengths)
    second_half_modes = np.array(fourier_modes[number_measured // 2:])
    tau = max(tau, find_autocorrelation_time(sample_autocovariance(second_half_modes, len(second_half_modes) // 2))) # in number of measurements
    equilibration_measurements = arguments.equilibration_factor * tau
    seconds = time.time() - start_time
    print(f'{number_measured} measurements, tau = {tau} measurements, equilibration = {equilibration_measurements} measurements', flush=True)

    # Check if both conditions to end the simulation are satisfied; declared as variable so it can be accessed outide while loop.
    is_finished = equilibration_measurements <= number_measured // 2 and number_measured - equilibration_measurements >= arguments.independent_measurements * tau
    write_output(is_finished)
    if is_finished:
        break

# Simulation is done.
triangulation.check_consistency()
print(f'Done in {seconds:.1f} s: {equilibration_measurements} equilibration and {number_measured - equilibration_measurements} usable measurements.', flush=True)


