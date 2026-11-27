# import numpy as np
# import pandas as pd
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
#
# import argparse
# import hashlib
# from pathlib import Path
#
# from audio_processing import *
#
# def audio_clip_audit(path):
#     # Read WAV:
#     y, sr = read_audio(path)
#
#     # Calculate RMS for each channel:
#     channels = np.atleast_2d(y)
#     channel_rms = np.sqrt(np.mean(channels ** 2, axis=1))
#
#     # Convert to mono:
#     mono = mono_and_resample_audio(y)
#
#     # Frequency analysis:
#     power_spectogram, rms, fft_frequencies = frequency_analysis(mono, sr)