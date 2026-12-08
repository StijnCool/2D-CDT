import h5py
from cdt.io import load_triangulation
with h5py.File('data/cdt_N576_T24_seed2.h5', 'r') as file:
    print(dict(file.attrs))
    slice_lengths = file['slice_lengths'][:]
    print(slice_lengths.shape, slice_lengths.sum(axis=1).min(), slice_lengths.sum(axis=1).max())  # every row should sum to N = 576
    triangulation = load_triangulation(file)
print(triangulation.spatial_slice_lengths(), slice_lengths[-1])  # these two should be equal