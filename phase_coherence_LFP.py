#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 5 of the LFP pipeline: per-session inter-region phase coherence.

Usage (run from the blech_clust directory, after validate_LFP_data.py and
remove_lfp_artifacts.py):
    python phase_coherence_LFP.py --dataset /path/to/dataset
    python phase_coherence_LFP.py --data-list /path/to/list_of_datasets.txt

Implements the phase-coherence analysis of Mahmood et al. (2023); see
lfp_phase_coherence.py for the method and where each setting comes from.
For each dataset this script:
  1. loads the cleaned LFP trials written by remove_lfp_artifacts.py (tastes
     excluded there are skipped) and pools the trials of all tastes,
  2. keeps the channels approved by validate_LFP_data and, for each region,
     picks the representative channel (closest to the region's mean phase)
     and, if the region has 2+ approved channels, a random channel pair for
     the intra-region control,
  3. computes STFT phase (0-100 Hz, 1 ms steps) in memory and, for every
     pair of regions, the phase coherence of the two representative channels
     with 500 bootstrap resamples of trials, a trial-shuffle control, and the
     intra-region control,
  4. saves into <data_dir>/LFP_analyses/phase_coherence/:
       - <name>_phase_coherence.npz: the values Step 6 combines (coherence
         per frequency and time, band summaries, baseline ranges, phase
         differences) and the settings used,
       - <name>_phase_coherence_summary.json: channels, trials, settings,
       - <name>_<A-B>_coherence_spectrogram.png/.svg: coherence by frequency
         and time for the region pair, the shuffle, and within each region,
       - <name>_<A-B>_band_coherence.png/.svg: coherence per frequency band
         with the shuffle, the baseline range, and lasting changes from
         baseline highlighted,
       - <name>_<A-B>_phase_difference.png/.svg: distribution of the phase
         difference between the regions over time, and during 0-2 s.
Nothing is written into the HDF5 file. grand_average_phase_coherence.py
(Step 6) combines sessions afterwards.
"""

import argparse
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from lfp_common import (
    DEFAULT_DATA_LIST,
    ephys_data,
    get_dataset_dirs,
    get_lfp_epoch_timing,
    get_taste_names_in_lfp_order,
    load_cleaned_lfps,
)
import lfp_phase_coherence as pc
from validate_LFP_data import json_default, validate_dataset

PHASE_HIST_BINS = 30
# Phase-difference-over-time histograms use every Nth STFT time point
PHASE_HIST_TIME_STEP = 10


def approved_channels_by_region(data_dir):
    """{REGION: sorted approved LFP positions}; regions compared ignoring
    case, so 'gc' and 'GC' are the same region."""
    validation = validate_dataset(data_dir, include_power_qc=False)
    by_region = {}
    for region, positions in validation["good_lfp_positions_by_region"].items():
        by_region.setdefault(pc.canonical_region(region), set()).update(
            int(p) for p in positions)
    return {region: sorted(positions)
            for region, positions in sorted(by_region.items()) if positions}


def band_phase_difference(unit_a, unit_b, freq_vec):
    """Per trial, band and time: angle of the band-averaged
    exp(i(phase_a - phase_b)). Returns trials x bands x time."""
    product = unit_a * np.conj(unit_b)
    return np.angle(pc.band_average(product, freq_vec, freq_axis=1))


def phase_histograms(band_diff, relative_time):
    """Histograms of the phase difference: over trials at each (subsampled)
    time, and over trials and time in the evoked window."""
    edges = np.linspace(-np.pi, np.pi, PHASE_HIST_BINS + 1)
    time_index = np.arange(0, band_diff.shape[-1], PHASE_HIST_TIME_STEP)
    over_time = np.stack([
        np.stack([np.histogram(band_diff[:, band, t], bins=edges)[0]
                  for t in time_index], axis=-1)
        for band in range(band_diff.shape[1])])
    evoked = band_diff[..., pc.time_mask(relative_time, pc.EVOKED_WINDOW_S)]
    evoked_hist = np.stack([
        np.histogram(evoked[:, band].ravel(), bins=edges)[0]
        for band in range(band_diff.shape[1])])
    return edges, relative_time[time_index], over_time, evoked_hist


def bootstrap_summary(boot, freq_vec, relative_time):
    """Mean/SD per frequency and per band, plus the band baseline range."""
    summary = pc.summarize_bootstrap(boot, freq_vec)
    band_boot = summary.pop("band_boot")
    summary["band_mean"] = band_boot.mean(axis=0)
    summary["band_sd"] = band_boot.std(axis=0)
    summary["band_limits"] = pc.baseline_limits(band_boot, relative_time)
    return {key: np.asarray(value, dtype=np.float32)
            for key, value in summary.items()}


def compute_session(data_dir, n_bootstrap, seed, step_seconds, n_jobs):
    """Compute all phase-coherence values for one dataset."""
    basename = os.path.basename(os.path.normpath(data_dir))
    print(f"\nProcessing session: {basename}")
    regions = approved_channels_by_region(data_dir)
    print("  Approved channels: " + ", ".join(
        f"{region} {len(positions)}" for region, positions in regions.items()))
    if len(regions) < 2:
        raise ValueError(
            f"needs approved channels in at least 2 regions, found "
            f"{list(regions) or 'none'}")

    dat = ephys_data.ephys_data(data_dir)
    dat.get_lfps()
    taste_names = get_taste_names_in_lfp_order(dat)
    timing = get_lfp_epoch_timing(dat)
    load_cleaned_lfps(dat, data_dir, taste_names)
    if not dat.lfp_array_list:
        raise ValueError("all tastes are excluded")
    # (trials, channels, samples): all retained tastes pooled, as in the
    # original analysis
    trials = np.concatenate(dat.lfp_array_list, axis=0)
    trial_counts = {name: int(array.shape[0]) for name, array
                    in zip(dat.active_taste_names, dat.lfp_array_list)}
    print(f"  {trials.shape[0]} trials pooled from "
          f"{len(trial_counts)} tastes: {trial_counts}")
    for positions in regions.values():
        if not np.isfinite(trials[:, positions]).all():
            raise ValueError("an approved channel has non-finite values")

    stft_params = pc.make_phase_stft_params(timing, step_seconds)
    rng = np.random.default_rng(seed)

    # Representative channel and intra-region pair per region
    channels = {}
    for region, positions in regions.items():
        index, distances = pc.select_representative_channel(
            [trials[:, p] for p in positions], stft_params)
        intra = (sorted(rng.choice(positions, 2, replace=False).tolist())
                 if len(positions) >= 2 else None)
        channels[region] = {
            "approved_positions": positions,
            "representative_position": positions[index],
            "phase_distance": distances.tolist(),
            "intra_pair_positions": intra,
        }
        print(f"  {region}: representative LFP position {positions[index]}"
              + (f", intra-region pair {intra}" if intra else
                 ", only 1 approved channel (no intra-region control)"))

    # Phase of each channel that is used, computed once
    phases = {}
    for info in channels.values():
        for position in ([info["representative_position"]]
                         + (info["intra_pair_positions"] or [])):
            if position not in phases:
                freq_vec, time_vec, phases[position] = pc.channel_phase(
                    trials[:, position], stft_params)
    relative_time = time_vec - timing["pre_stim_s"]
    n_trials = trials.shape[0]
    arrays = {}

    def phase_of(position):
        return phases[position]

    for region, info in channels.items():
        if info["intra_pair_positions"] is None:
            continue
        a, b = (phase_of(p) for p in info["intra_pair_positions"])
        boot = pc.bootstrap_coherence(
            a, b, pc.bootstrap_indices(n_trials, n_bootstrap, rng), n_jobs)
        for key, value in bootstrap_summary(
                boot, freq_vec, relative_time).items():
            arrays[f"intra__{region}__{key}"] = value
        del boot

    pairs = []
    for region_a, region_b in itertools.combinations(sorted(channels), 2):
        label = pc.pair_label(region_a, region_b)
        pairs.append(label)
        print(f"  Coherence {label} ({n_bootstrap} bootstrap resamples)")
        a = phase_of(channels[region_a]["representative_position"])
        b = phase_of(channels[region_b]["representative_position"])
        arrays[f"pair__{label}__point"] = pc.phase_coherence(
            a, b).astype(np.float32)
        arrays[f"pair__{label}__phase_diff_mean"] = pc.mean_phase_difference(
            a, b).astype(np.float32)
        indices = pc.bootstrap_indices(n_trials, n_bootstrap, rng)
        boot = pc.bootstrap_coherence(a, b, indices, n_jobs)
        for key, value in bootstrap_summary(
                boot, freq_vec, relative_time).items():
            arrays[f"pair__{label}__inter_{key}"] = value
        del boot
        indices = pc.bootstrap_indices(n_trials, n_bootstrap, rng)
        boot = pc.bootstrap_shuffle_coherence(a, b, indices, n_jobs)
        for key, value in bootstrap_summary(
                boot, freq_vec, relative_time).items():
            arrays[f"pair__{label}__shuffle_{key}"] = value
        del boot
        edges, hist_time, over_time, evoked_hist = phase_histograms(
            band_phase_difference(a, b, freq_vec), relative_time)
        arrays[f"pair__{label}__phase_hist"] = over_time.astype(np.int32)
        arrays[f"pair__{label}__evoked_phase_hist"] = evoked_hist.astype(
            np.int32)
        arrays["phase_hist_edges"] = edges
        arrays["phase_hist_time"] = hist_time

    metadata = {
        "dataset": basename,
        "data_dir": data_dir,
        "regions": list(channels),
        "pairs": pairs,
        "channels": channels,
        "tastes": dat.active_taste_names,
        "taste_indices": dat.active_taste_indices.tolist(),
        "trial_counts": trial_counts,
        "n_trials": int(n_trials),
        "settings": {
            "n_bootstrap": int(n_bootstrap),
            "seed": seed,
            "stft_params": stft_params,
            "step_seconds": step_seconds,
            "pre_stim_s": timing["pre_stim_s"],
            "bands": pc.PHASE_BANDS,
            "baseline_window_s": pc.BASELINE_WINDOW_S,
            "baseline_percentiles": pc.BASELINE_PERCENTILES,
            "evoked_window_s": pc.EVOKED_WINDOW_S,
        },
        "method_reference": (
            "Mahmood et al. 2023 J Neurosci 43(3):386-404; "
            "github.com/abuzarmahmood/Mahmood_2023_BLA_GC@9c54acb "
            "lfp_phase_coherence/updated"),
    }
    arrays["freq_vec"] = freq_vec
    arrays["relative_time"] = relative_time
    return metadata, arrays


def save_session(data_dir, metadata, arrays):
    out_dir = pc.session_output_dir(data_dir)
    os.makedirs(out_dir, exist_ok=True)
    results_path = pc.session_results_path(data_dir)
    np.savez_compressed(
        results_path, metadata_json=np.array(json.dumps(
            metadata, default=json_default)), **arrays)
    summary_path = results_path.replace(".npz", "_summary.json")
    with open(summary_path, "w") as f:
        json.dump(metadata, f, indent=2, default=json_default)
    print(f"  Results saved to {results_path}")
    return out_dir


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def save_figure(fig, save_base):
    fig.savefig(f"{save_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{save_base}.svg", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_coherence_spectrograms(save_base, basename, label, arrays):
    """Bootstrap-mean coherence by frequency and time: region pair, shuffle,
    and intra-region for each region of the pair."""
    freq_vec = arrays["freq_vec"]
    time_ms = arrays["relative_time"] * 1000
    panels = [(f"{label} inter-region", arrays[f"pair__{label}__inter_mean"]),
              ("Trial shuffle", arrays[f"pair__{label}__shuffle_mean"])]
    for region in label.split("-"):
        key = f"intra__{region}__mean"
        if key in arrays:
            panels.append((f"{region} intra-region", arrays[key]))
    vmax = max(float(np.nanmax(values)) for _, values in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5),
                             sharey=True, squeeze=False)
    for ax, (title, values) in zip(axes[0], panels):
        mesh = ax.pcolormesh(time_ms, freq_vec, values, shading="nearest",
                             cmap="viridis", vmin=0, vmax=vmax,
                             rasterized=True)
        ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
        ax.set_xlim(np.array(pc.PLOT_WINDOW_S) * 1000)
        ax.set_title(title)
        ax.set_xlabel("Time from taste delivery (ms)")
    axes[0, 0].set_ylabel("Frequency (Hz)")
    fig.colorbar(mesh, ax=axes[0].tolist(), label="Phase coherence")
    fig.suptitle(f"{basename}: phase coherence (mean of bootstrap)", y=1.02)
    save_figure(fig, save_base)


def plot_band_coherence(save_base, basename, label, arrays, step_seconds):
    """Per band: coherence and shuffle (mean +/- 3 SD of bootstrap), the
    baseline range (red), and lasting changes from baseline (yellow)."""
    time_ms = arrays["relative_time"] * 1000
    mean = arrays[f"pair__{label}__inter_band_mean"]
    sd = arrays[f"pair__{label}__inter_band_sd"]
    shuffle_mean = arrays[f"pair__{label}__shuffle_band_mean"]
    shuffle_sd = arrays[f"pair__{label}__shuffle_band_sd"]
    limits = arrays[f"pair__{label}__inter_band_limits"]
    deviation = pc.deviation_from_baseline(mean, limits, step_seconds)

    fig, axes = plt.subplots(len(pc.PHASE_BANDS), 1, sharex=True,
                             figsize=(8, 2.2 * len(pc.PHASE_BANDS)))
    for band, (ax, (name, low, high)) in enumerate(zip(axes, pc.PHASE_BANDS)):
        ax.plot(time_ms, mean[band], label="Inter-region")
        ax.fill_between(time_ms, mean[band] - 3 * sd[band],
                        mean[band] + 3 * sd[band], alpha=0.3)
        ax.plot(time_ms, shuffle_mean[band], label="Shuffle")
        ax.fill_between(time_ms, shuffle_mean[band] - 3 * shuffle_sd[band],
                        shuffle_mean[band] + 3 * shuffle_sd[band], alpha=0.4)
        for limit in limits[band]:
            ax.axhline(limit, color="red", alpha=0.5, linewidth=1)
        for start, stop in pc.contiguous_runs(deviation[band]):
            ax.axvspan(time_ms[start], time_ms[stop - 1], color="yellow",
                       alpha=0.3, linewidth=0)
        ax.axvline(0, color="k", linestyle="--", linewidth=1)
        ax.set_title(f"{name} ({low}-{high} Hz)", fontsize=10)
        ax.set_ylabel("Coherence")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlim(np.array(pc.PLOT_WINDOW_S) * 1000)
    axes[-1].set_xlabel("Time from taste delivery (ms)")
    fig.suptitle(f"{basename}: {label} phase coherence\n"
                 "shading = 3 SD of bootstrap; red = baseline 2.5-97.5%; "
                 "yellow = lasting change from baseline", fontsize=10)
    fig.tight_layout()
    save_figure(fig, save_base)


def plot_phase_difference(save_base, basename, label, arrays):
    """Per band: distribution over trials of the phase difference at each
    time (left) and pooled over the evoked window (right, polar). A peak
    away from 0 means one region consistently leads the other, which volume
    conduction alone would not produce."""
    edges = arrays["phase_hist_edges"]
    centers = (edges[:-1] + edges[1:]) / 2
    hist_time_ms = arrays["phase_hist_time"] * 1000
    over_time = arrays[f"pair__{label}__phase_hist"]
    evoked = arrays[f"pair__{label}__evoked_phase_hist"]
    n_bands = len(pc.PHASE_BANDS)
    fig = plt.figure(figsize=(11, 2.4 * n_bands))
    for band, (name, low, high) in enumerate(pc.PHASE_BANDS):
        ax = plt.subplot2grid((n_bands, 3), (band, 0), colspan=2, fig=fig)
        ax.pcolormesh(hist_time_ms, centers, over_time[band],
                      shading="nearest", cmap="viridis", rasterized=True)
        ax.axvline(0, color="red", linestyle="--", linewidth=1)
        ax.axhline(0, color="white", linestyle=":", linewidth=1)
        ax.set_xlim(np.array(pc.PLOT_WINDOW_S) * 1000)
        ax.set_ylabel("Phase diff. (rad)")
        ax.set_title(f"{name} ({low}-{high} Hz)", fontsize=10)
        if band == n_bands - 1:
            ax.set_xlabel("Time from taste delivery (ms)")
        polar = plt.subplot2grid((n_bands, 3), (band, 2), fig=fig,
                                 projection="polar")
        density = evoked[band] / max(evoked[band].sum(), 1)
        polar.bar(centers, density, width=np.diff(edges), alpha=0.8)
        polar.set_yticklabels([])
        polar.set_title("0-2 s", fontsize=9)
    fig.suptitle(f"{basename}: {label} phase difference "
                 f"({label.split('-')[0]} minus {label.split('-')[1]})",
                 fontsize=11)
    fig.tight_layout()
    save_figure(fig, save_base)


def plot_session(out_dir, metadata, arrays, step_seconds):
    basename = metadata["dataset"]
    for label in metadata["pairs"]:
        base = os.path.join(out_dir, f"{basename}_{label}")
        plot_coherence_spectrograms(
            f"{base}_coherence_spectrogram", basename, label, arrays)
        plot_band_coherence(
            f"{base}_band_coherence", basename, label, arrays, step_seconds)
        plot_phase_difference(
            f"{base}_phase_difference", basename, label, arrays)
    print(f"  Figures saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--data-list", default=DEFAULT_DATA_LIST,
        help="Text file containing one dataset directory per line. If "
             "neither --data-list nor --dataset is given, a dialog "
             "asks for a dataset folder or a list file.")
    parser.add_argument(
        "--dataset", action="append", default=[],
        help="Process only this dataset path; may be provided multiple "
             "times. Overrides --data-list.")
    parser.add_argument(
        "--n-bootstrap", type=int, default=pc.N_BOOTSTRAP,
        help=f"Bootstrap resamples (default {pc.N_BOOTSTRAP}).")
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed (bootstrap, shuffle, intra-region channel pair).")
    parser.add_argument(
        "--step-ms", type=float, default=pc.PHASE_STFT_STEP_SECONDS * 1000,
        help="STFT time step in ms (default 1, as in the original). Larger "
             "steps use less memory and time.")
    parser.add_argument(
        "--n-jobs", type=int, default=min(8, os.cpu_count() or 1),
        help="Threads for the bootstrap (default: up to 8).")
    args = parser.parse_args()
    if args.n_bootstrap < 10:
        parser.error("--n-bootstrap must be at least 10")
    step_seconds = args.step_ms / 1000

    data_dirs = get_dataset_dirs(args.dataset, args.data_list)
    failed = []
    for data_dir in data_dirs:
        try:
            metadata, arrays = compute_session(
                data_dir, args.n_bootstrap, args.seed, step_seconds,
                args.n_jobs)
            out_dir = save_session(data_dir, metadata, arrays)
            plot_session(out_dir, metadata, arrays, step_seconds)
        except Exception as error:
            print(f"  ERROR processing {data_dir}: {error}")
            failed.append(data_dir)

    if failed:
        print(f"\n{len(failed)} dataset(s) failed:")
        for data_dir in failed:
            print(f"  {data_dir}")
        sys.exit(1)


if __name__ == "__main__":
    main()
