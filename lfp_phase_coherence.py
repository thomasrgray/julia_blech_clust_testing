"""Phase-coherence calculations shared by Steps 5 and 6 of the LFP pipeline.

Not run directly. phase_coherence_LFP.py (one session at a time) and
grand_average_phase_coherence.py (across sessions) both use these functions,
so the two always agree on the method and its settings.

Method
------
This is an implementation of the LFP phase-coherence analysis of
Mahmood et al. (2023), "Coupled Dynamics of Stimulus-Evoked Gustatory
Cortical and Basolateral Amygdalar Activity", J. Neurosci. 43(3):386-404,
written from the executable scripts in
https://github.com/abuzarmahmood/Mahmood_2023_BLA_GC (commit 9c54acb),
lfp_phase_coherence/updated/lfp_coherence_aggregate.py (per-session values)
and lfp_coherence_sig_test.py (comparisons across sessions), used with the
permission of its author, Abuzar Mahmood (Katz lab). Their README
describes methods those scripts do not use (multitapers, cluster/FDR tests,
...); only what the scripts actually do is implemented here.

For each session, using the cleaned trials of every retained taste pooled
together (as the original pools all tastes):

  1. STFT phase of every approved channel (Hann window of 500 samples at
     1 kHz, 1 ms step, frequencies below 100 Hz, linear detrend of each
     trial - the same settings as ephys_data.calc_stft).
  2. One representative channel per region: the channel whose phase is
     closest to the region's mean phase, summed over trials, frequencies and
     time. As in the original, the mean and distance are arithmetic on the
     phase angles in radians (not circular statistics).
  3. Inter-region phase coherence at every frequency and time:
         coherence = | mean over trials of exp(i * (phase_A - phase_B)) |
     1 = the phase difference between the two regions is identical on every
     trial; 0 = it is random from trial to trial.
  4. 500 bootstrap resamples of trials (with replacement) give the
     distribution of that coherence. Two controls are bootstrapped the same
     way: a trial SHUFFLE (region A's trials resampled independently of
     region B's, which breaks the trial-by-trial pairing) and INTRA-region
     coherence between two randomly chosen channels of the same region.

Across sessions (lfp_coherence_sig_test.py), each session contributes:
  * a change from baseline: at each time, the session's mean (bootstrap)
    coherence is compared with the 2.5-97.5 percentile range of its own
    bootstrap values in the baseline window; runs outside that range
    shorter than MIN_DEVIATION_S are ignored,
  * a comparison with the shuffle: mean coherence > shuffle mean +
    SHUFFLE_SD_THRESHOLD x shuffle SD,
  * mean values in the evoked window and in the taste-processing epochs.

The original's time windows were written relative to a stimulus at 2 s into
the epoch; here they are relative to stimulus delivery (0 s), which is taken
from the data exactly as in the rest of the pipeline.
"""

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import scipy.signal

# ---------------------------------------------------------------------------
# Settings (taken from the original scripts unless noted)
# ---------------------------------------------------------------------------
PHASE_MAX_FREQ_HZ = 100            # dat.stft_params['max_freq'] = 100
PHASE_STFT_WINDOW_SECONDS = 0.5    # 500 samples at 1 kHz
PHASE_STFT_STEP_SECONDS = 0.001    # window overlap of 499 samples
# The STFT covers the first 5 s of each LFP epoch, as in the original
# (ephys_data default time_range_tuple (0, 5); with stimulus delivery 2 s into
# the epoch this is -2 to +3 s). Within-session z-scores use this whole span.
PHASE_STFT_EPOCH_SECONDS = 5.0

# (name, low Hz, high Hz): low inclusive, high exclusive, as in the original
PHASE_BANDS = [
    ("Theta", 3, 8),
    ("Alpha", 8, 13),
    ("Beta", 13, 30),
    ("Low gamma", 30, 70),
    ("High gamma", 70, 100),
]

N_BOOTSTRAP = 500
# Original: 1250-1750 ms with stimulus at 2000 ms
BASELINE_WINDOW_S = (-0.75, -0.25)
# Original: "evoked" 2-4 s with stimulus at 2 s
EVOKED_WINDOW_S = (0.0, 2.0)
# Original: deviations shorter than 100 bins of 1 ms are dropped
MIN_DEVIATION_S = 0.1
BASELINE_PERCENTILES = (2.5, 97.5)
SHUFFLE_SD_THRESHOLD = 3
# Original epochs (ms, stimulus at 0): pre_stim, stim, identity, palatability
EPOCHS = [
    ("pre_stim", -0.5, 0.0),
    ("stim", 0.0, 0.3),
    ("identity", 0.3, 0.85),
    ("palatability", 0.85, 1.3),
]
PLOT_WINDOW_S = (-1.0, 2.5)

PHASE_COHERENCE_FOLDER = "phase_coherence"   # inside <session>/LFP_analyses


def pair_label(region_a, region_b):
    return f"{region_a}-{region_b}"


def canonical_region(name):
    """Region names are compared without regard to case (gc == GC)."""
    return str(name).strip().upper()


def session_output_dir(data_dir):
    return os.path.join(data_dir, "LFP_analyses", PHASE_COHERENCE_FOLDER)


def session_results_path(data_dir):
    basename = os.path.basename(os.path.normpath(data_dir))
    return os.path.join(
        session_output_dir(data_dir), f"{basename}_phase_coherence.npz")


# ---------------------------------------------------------------------------
# STFT phase
# ---------------------------------------------------------------------------
def make_phase_stft_params(timing, step_seconds=PHASE_STFT_STEP_SECONDS,
                           epoch_seconds=PHASE_STFT_EPOCH_SECONDS):
    """STFT settings (same keys as ephys_data.stft_params). The STFT covers
    the first epoch_seconds of each epoch (None = the whole epoch)."""
    window = int(round(PHASE_STFT_WINDOW_SECONDS * timing["fs"]))
    step = int(round(step_seconds * timing["fs"]))
    if not 1 <= step <= window:
        raise ValueError(f"STFT step must be 1 to {window} samples, got {step}")
    end_s = timing["total_s"]
    if epoch_seconds is not None:
        end_s = min(end_s, epoch_seconds)
    return {
        "Fs": timing["fs"],
        "signal_window": window,
        "window_overlap": window - step,
        "max_freq": PHASE_MAX_FREQ_HZ,
        "time_range_tuple": (0, end_s),
    }


def stft_trials(trials, stft_params):
    """Complex STFT of each row of trials (trials x samples).

    Matches ephys_data.calc_stft (linear detrend, Hann window, frequencies
    below max_freq, times inside time_range_tuple) but does all trials at
    once. Returns (freq_vec, time_vec, stft) with stft trials x freq x time.
    """
    freqs, times, stft = scipy.signal.stft(
        scipy.signal.detrend(np.asarray(trials, dtype=float), axis=-1),
        fs=stft_params["Fs"], window="hann",
        nperseg=stft_params["signal_window"],
        noverlap=stft_params["window_overlap"], axis=-1)
    start, end = stft_params["time_range_tuple"]
    freq_mask = freqs < stft_params["max_freq"]
    time_mask = (times >= start) & (times < end)
    return (freqs[freq_mask], times[time_mask],
            stft[:, freq_mask][..., time_mask])


def channel_phase(trials, stft_params):
    """Unit phase vectors exp(i*phase), complex64, trials x freq x time."""
    freqs, times, stft = stft_trials(trials, stft_params)
    magnitude = np.abs(stft)
    unit = np.divide(stft, magnitude, out=np.zeros_like(stft),
                     where=magnitude > 0)
    return freqs, times, unit.astype(np.complex64)


# ---------------------------------------------------------------------------
# Representative channel per region
# ---------------------------------------------------------------------------
def select_representative_channel(trials_by_channel, stft_params):
    """Index of the channel whose phase is closest to the region mean.

    trials_by_channel is a list with, for each channel, its trials x samples
    array. Like the original, the region mean is the arithmetic mean of the
    phase angles over channels and the distance is the summed absolute
    difference over trials, frequencies and time. Channels are processed one
    at a time (two passes) so a region's full phase array is never held in
    memory. Returns (index, distance of every channel).
    """
    if len(trials_by_channel) == 1:
        return 0, np.zeros(1)
    phase_sum = None
    for trials in trials_by_channel:
        _, _, stft = stft_trials(trials, stft_params)
        angle = np.angle(stft).astype(np.float64)
        phase_sum = angle if phase_sum is None else phase_sum + angle
    mean_phase = phase_sum / len(trials_by_channel)
    del phase_sum
    distances = np.empty(len(trials_by_channel))
    for index, trials in enumerate(trials_by_channel):
        _, _, stft = stft_trials(trials, stft_params)
        distances[index] = np.abs(np.angle(stft) - mean_phase).sum()
    return int(np.argmin(distances)), distances


# ---------------------------------------------------------------------------
# Coherence and its bootstrap
# ---------------------------------------------------------------------------
def phase_coherence(unit_a, unit_b):
    """|mean over trials of exp(i(phase_a - phase_b))|, freq x time."""
    return np.abs(np.mean(unit_a * np.conj(unit_b), axis=0))


def mean_phase_difference(unit_a, unit_b):
    """Circular mean of phase_a - phase_b over trials (radians)."""
    return np.angle(np.mean(unit_a * np.conj(unit_b), axis=0))


def bootstrap_indices(n_trials, n_bootstrap, rng):
    return rng.integers(0, n_trials, size=(n_bootstrap, n_trials))


def bootstrap_coherence(unit_a, unit_b, indices, n_jobs=1):
    """Coherence for each bootstrap resample of matched trial pairs.

    indices is n_bootstrap x n_trials (from bootstrap_indices). The same
    trials are drawn for both regions, keeping each trial's pair intact.
    Returns float32, n_bootstrap x freq x time.
    """
    n_trials = unit_a.shape[0]
    product = (unit_a * np.conj(unit_b)).reshape(n_trials, -1)
    # Resampling with replacement = weighting each trial by how many times
    # it was drawn, so every resample is one row of a matrix product.
    counts = np.zeros((len(indices), n_trials), dtype=np.float32)
    for row, draw in enumerate(indices):
        np.add.at(counts[row], draw, 1)
    out = np.empty((len(indices), product.shape[1]), dtype=np.float32)

    def run(rows):
        out[rows] = np.abs(counts[rows] @ product) / n_trials

    _run_in_chunks(run, len(indices), n_jobs)
    return out.reshape(len(indices), *unit_a.shape[1:])


def bootstrap_shuffle_coherence(unit_a, unit_b, indices, n_jobs=1):
    """Shuffle control: region A's trials resampled against B's trials.

    As in the original, trial k of region B (in its own order) is paired
    with trial indices[r, k] of region A, so pairs no longer come from the
    same trial. Returns float32, n_bootstrap x freq x time.
    """
    conj_b = np.conj(unit_b)
    out = np.empty((len(indices), *unit_a.shape[1:]), dtype=np.float32)

    def run(rows):
        for row in rows:
            out[row] = np.abs(np.mean(unit_a[indices[row]] * conj_b, axis=0))

    _run_in_chunks(run, len(indices), n_jobs)
    return out


def _run_in_chunks(function, n_rows, n_jobs):
    """Call function on row ranges, in threads (numpy releases the GIL)."""
    n_jobs = max(1, min(int(n_jobs), n_rows))
    chunks = np.array_split(np.arange(n_rows), n_jobs)
    if n_jobs == 1:
        function(chunks[0])
        return
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        list(pool.map(function, chunks))


# ---------------------------------------------------------------------------
# Bands, baseline and comparisons
# ---------------------------------------------------------------------------
def band_frequency_masks(freq_vec, bands=PHASE_BANDS):
    """One boolean mask per band: int(frequency) in [low, high), as in the
    original (np.arange(low, high) membership)."""
    masks = []
    for name, low, high in bands:
        mask = np.array([low <= int(f) < high for f in freq_vec])
        if not mask.any():
            raise ValueError(
                f"No STFT frequencies in the {name} band ({low}-{high} Hz)")
        masks.append(mask)
    return masks


def band_average(array, freq_vec, bands=PHASE_BANDS, freq_axis=-2):
    """Average over the frequencies of each band; bands replace freq_axis."""
    array = np.moveaxis(array, freq_axis, -1)
    averaged = np.stack(
        [array[..., mask].mean(axis=-1)
         for mask in band_frequency_masks(freq_vec, bands)], axis=-1)
    return np.moveaxis(averaged, -1, freq_axis)


def time_mask(relative_time, window):
    start, end = window
    mask = (relative_time >= start) & (relative_time <= end)
    if not mask.any():
        raise ValueError(
            f"No STFT time points between {start:g} and {end:g} s")
    return mask


def baseline_limits(band_boot, relative_time, window=BASELINE_WINDOW_S,
                    percentiles=BASELINE_PERCENTILES):
    """Per band, percentiles of bootstrap coherence pooled over the baseline
    window. band_boot is n_bootstrap x bands x time; returns bands x 2."""
    baseline = band_boot[..., time_mask(relative_time, window)]
    return np.stack([np.percentile(baseline[:, band], percentiles)
                     for band in range(band_boot.shape[1])])


def original_chunks(values):
    """Runs of non-zero values exactly as the original's
    extract_contiguous_chunks finds them: +1 and -1 next to each other form
    one run, and a run is only recorded once a zero follows it (so a run
    reaching the last time point is never recorded). Returns index arrays."""
    chunks = []
    current = []
    last_nonzero = False
    for index, value in enumerate(values):
        if value != 0:
            current.append(index)
            last_nonzero = True
        else:
            if last_nonzero:
                chunks.append(current)
                last_nonzero = False
            current = []
    return [np.array(chunk) for chunk in chunks]


def contiguous_runs(values):
    """(start, stop) index pairs of the runs of non-zero values."""
    nonzero = np.concatenate([[0], (np.asarray(values) != 0).astype(int), [0]])
    edges = np.flatnonzero(np.diff(nonzero))
    return list(zip(edges[::2], edges[1::2]))


def deviation_from_baseline(mean_coherence, limits, step_seconds,
                            min_duration_s=MIN_DEVIATION_S):
    """-1 / 0 / +1 where the mean coherence is below / inside / above the
    baseline range, with runs shorter than min_duration_s set to 0.

    Runs are found exactly as in the original (original_chunks): adjacent
    increases and decreases count as one run, and a run that reaches the
    last time point is always kept. mean_coherence is bands x time, limits
    bands x 2.
    """
    deviation = ((mean_coherence > limits[:, 1:2]).astype(int)
                 - (mean_coherence < limits[:, 0:1]).astype(int))
    min_bins = int(round(min_duration_s / step_seconds))
    for band in range(deviation.shape[0]):
        for chunk in original_chunks(deviation[band]):
            if len(chunk) < min_bins:
                deviation[band, chunk] = 0
    return deviation


def above_shuffle(mean_coherence, shuffle_mean, shuffle_sd,
                  n_sd=SHUFFLE_SD_THRESHOLD):
    """True where coherence > shuffle mean + n_sd shuffle SD."""
    return mean_coherence > shuffle_mean + n_sd * shuffle_sd


def epoch_means(values, relative_time, epochs=EPOCHS):
    """Mean of values (..., time) inside each epoch: {epoch name: array}."""
    return {name: values[..., time_mask(relative_time, (start, end))]
            .mean(axis=-1) for name, start, end in epochs}


def summarize_bootstrap(boot, freq_vec):
    """Per-frequency mean/SD and per-band bootstrap values of one bootstrap
    array (n_bootstrap x freq x time)."""
    return {
        "mean": boot.mean(axis=0),
        "sd": boot.std(axis=0),
        "band_boot": band_average(boot, freq_vec).astype(np.float32),
    }
