import numpy as np


def sample_autocovariance(series, maximum_time):
    ''' 
    Sample autocovariance of the series for t = 0, 1, ..., maximum_time-1. 
    Updated version which uses FFT
    '''
    shifted_series = series - np.mean(series)
    length = len(series)
    fourier = np.fft.rfft(shifted_series, 2 * length)
    sums_over_pairs = np.fft.irfft(fourier * np.conj(fourier), 2 * length)[:maximum_time] # sum_s x[s] x[s+t] for every t; this is the inverse FFT of |FFT(x)|^2
    return sums_over_pairs / (length - np.arange(maximum_time))


def find_autocorrelation_time(autocovariance):
    ''' Return tau = {first t with autocovaraince[t] < autocovariance[0]/e} or len(autocovariance) if no such tau exists. '''
    valid_taus = np.nonzero(autocovariance < autocovariance[0] * np.exp(-1))[0]
    return valid_taus[0] if len(valid_taus) > 0 else len(autocovariance)


def slowest_fourier_mode(slice_lengths):
    ''' |L_{k=1}| = |sum_t L_t exp(2 pi i t/T)|: how unevenly the volume is spread over time. Slowest equilibriating observable. '''
    T = len(slice_lengths)
    return np.abs(np.sum(slice_lengths * np.exp(2j * np.pi * np.arange(T) / T)))

