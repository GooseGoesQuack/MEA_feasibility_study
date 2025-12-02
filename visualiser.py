import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import decimate, butter, filtfilt

channel = 0
# in seconds:
start = 0
duration = 0.1
fs = 20000
target_fs=16000
decimation_factor = fs // target_fs
path = 'data/EE_049.dat'
hp_cutoff = 50 

data = np.memmap(path, dtype='int16', mode='r', shape=(58136000, 64))
chunk = data[start * fs:int((start + duration) * fs), channel]

hp_norm = hp_cutoff / (fs / 2)
b, a = butter(3, hp_norm, btype='highpass')
hp_filtered = filtfilt(b, a, chunk)

chunk_downsampled = decimate(hp_filtered, decimation_factor)

time = np.arange(len(chunk)) / fs
time_downsampled = np.arange(len(chunk_downsampled)) / target_fs

plt.figure(figsize=(16, 9))
plt.plot(time, chunk)
plt.plot(time_downsampled, chunk_downsampled)
plt.show()




