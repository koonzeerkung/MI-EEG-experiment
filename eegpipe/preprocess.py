"""Signal preprocessing shared by training (PhysioNet) and live use (Emotiv EPOC X).

Everything the model sees must pass through `preprocess` (offline) or
`OnlineFilter` (live, chunk by chunk). Both give the same output, so the model
sees the same kind of signal in training and on the headset.
"""
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

# Emotiv EPOC X channels, in the order the headset exports them.
EMOTIV_CHANNELS = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2",
                   "P8", "T8", "FC6", "F4", "F8", "AF4"]
SFREQ = 128             # Hz, Emotiv setting we use
BAND = (1.0, 40.0)      # Hz, inside the Emotiv hardware band (0.16-43 Hz)
FILTER_ORDER = 4        # Butterworth order (band-pass doubles it to 8 poles)


def bandpass_sos(sfreq=SFREQ, band=BAND, order=FILTER_ORDER):
    return butter(order, band, btype="bandpass", fs=sfreq, output="sos")


def common_average(x):
    """Subtract the mean of all channels at every sample (x: channels x samples).

    Any reference signal r(t) shared by every channel cancels out, so data
    recorded against different references become comparable.
    """
    return x - x.mean(axis=0, keepdims=True)


class OnlineFilter:
    """Causal band-pass that keeps its state between calls.

    Feed a stream chunk by chunk (chunks: channels x samples) and the output
    is identical to filtering the whole recording at once. Causal = uses only
    past samples, which is the only kind of filter possible on a live headset.
    """

    def __init__(self, sfreq=SFREQ, band=BAND):
        self.sos = bandpass_sos(sfreq, band)
        self.zi = None

    def __call__(self, x):
        if self.zi is None:
            # start in the steady state for the first sample: avoids a big
            # transient from the DC offset at the start of a recording
            self.zi = sosfilt_zi(self.sos)[:, None, :] * x[None, :, :1]
        y, self.zi = sosfilt(self.sos, x, axis=-1, zi=self.zi)
        return y


def preprocess(x, sfreq=SFREQ):
    """Continuous recording (channels x samples, uV, EMOTIV_CHANNELS order)
    -> common average reference -> causal 1-40 Hz band-pass."""
    return OnlineFilter(sfreq)(common_average(np.asarray(x, dtype=np.float64)))
