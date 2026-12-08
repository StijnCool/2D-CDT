import numpy as np


def sample_autocovariance(series, maximum_time):
    ''' Sample autocovariance of the series for t = 0, 1, ..., maximum_time-1. '''
    shifted_series = series - np.mean(series)
    return np.array([np.dot(shifted_series[:len(series)-t], shifted_series[t:]) / (len(series)-t) for t in range(maximum_time)])


def find_autocorrelation_time(autocovariance):
    ''' Return tau = {first t with autocovaraince[t] < autocovariance[0]/e} or len(autocovariance) if no such tau exists. '''
    valid_taus = np.nonzero(autocovariance < autocovariance[0] * np.exp(-1))[0]
    return valid_taus[0] if len(valid_taus) > 0 else len(autocovariance)


def slowest_fourier_mode(slice_lengths):
    ''' |L_{k=1}| = |sum_t L_t exp(2 pi i t/T)|: how unevenly the volume is spread over time. Slowest equilibriating observable. '''
    T = len(slice_lengths)
    return np.abs(np.sum(slice_lengths * np.exp(2j * np.pi * np.arange(T) / T)))

