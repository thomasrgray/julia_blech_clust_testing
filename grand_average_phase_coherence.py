#!/usr/bin/env python3
"""Step 6 of the LFP pipeline: phase coherence combined across sessions.

Usage (run from the blech_clust directory, after phase_coherence_LFP.py):
    python grand_average_phase_coherence.py --data-list /path/to/list.txt
    python grand_average_phase_coherence.py --dataset /path/a \\
        --dataset /path/b --output-dir /path/to/results

Reads each session's <session>/LFP_analyses/phase_coherence/
<name>_phase_coherence.npz written by Step 5 (nothing is recomputed) and
follows the cross-session comparisons of Mahmood et al. (2023),
lfp_coherence_sig_test.py; see lfp_phase_coherence.py for the method. Each
session counts once. Region pairs (e.g. GC-PC) are matched by region name,
ignoring case.

Outputs, in --output-dir/phase_coherence/, for each region pair <A-B>:
  <A-B>_grand_average_coherence_spectrogram.png/.svg
        mean over sessions of the coherence by frequency and time: the
        region pair, the trial shuffle, and their difference
  <A-B>_evoked_coherence_comparison.png/.svg
        mean coherence 0-2 s after delivery per band: inter-region vs
        intra-region vs shuffle, one point per session
  <A-B>_fraction_above_shuffle.png/.svg
        fraction of sessions whose coherence is above shuffle mean + 3 SD,
        over time, per band
  <A-B>_change_from_baseline.png/.svg
        per band: each session's lasting increases/decreases from its own
        baseline range (top) and the fraction of sessions changed (bottom)
  <A-B>_intra_region_coherence.png/.svg
        intra-region coherence over time (z-scored within session)
  <A-B>_epoch_coherence.png/.svg
        z-scored coherence in the pre-stimulus, stimulus, identity and
        palatability epochs
  <A-B>_phase_coherence_summary.csv
        one row per session, band, measure and time window (raw values)
  phase_coherence_sessions.json
        which sessions were included or skipped, and why
"""

import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from lfp_common import DEFAULT_DATA_LIST, DEFAULT_GRAND_AVERAGE_DIR, \
    get_dataset_dirs
import lfp_phase_coherence as pc

EPOCH_COLORS = ["#BBBBBB", "#FFD2DA", "#FFBF4C", "#A64CA6"]


def load_session(data_dir):
    """Return (metadata, arrays) saved by phase_coherence_LFP.py."""
    path = pc.session_results_path(data_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Run phase_coherence_LFP.py first.")
    with np.load(path) as saved:
        arrays = {key: saved[key] for key in saved.files}
    metadata = json.loads(str(arrays.pop("metadata_json")))
    return metadata, arrays


def zscore_time(values):
    """Z-score along the last (time) axis."""
    mean = values.mean(axis=-1, keepdims=True)
    sd = np.maximum(values.std(axis=-1, keepdims=True), np.finfo(float).eps)
    return (values - mean) / sd


def collect(data_dirs):
    """Group the sessions' results by region pair.

    Returns (groups, reference, log): groups[pair] is a list of per-session
    dicts; reference holds the frequency/time axes every session must share.
    """
    groups = {}
    reference = {}
    log = []
    for data_dir in data_dirs:
        dataset = os.path.basename(os.path.normpath(data_dir))
        try:
            metadata, arrays = load_session(data_dir)
        except Exception as error:
            print(f"  ERROR loading {data_dir}: {error}")
            log.append({"dataset": dataset, "status": "failed",
                        "reason": str(error)})
            continue
        freq_vec, relative_time = arrays["freq_vec"], arrays["relative_time"]
        if not reference:
            reference.update(freq_vec=freq_vec, relative_time=relative_time,
                             step=metadata["settings"]["step_seconds"])
        elif (freq_vec.shape != reference["freq_vec"].shape
              or relative_time.shape != reference["relative_time"].shape
              or not np.allclose(freq_vec, reference["freq_vec"])
              or not np.allclose(relative_time, reference["relative_time"])):
            reason = ("frequency/time axes differ from the first session "
                      "(different epoch, sampling rate or --step-ms)")
            print(f"Skipping {dataset}: {reason}")
            log.append({"dataset": dataset, "status": "skipped",
                        "reason": reason})
            continue
        for label in metadata["pairs"]:
            region_a, region_b = label.split("-")
            entry = {
                "dataset": dataset,
                "inter_mean": arrays[f"pair__{label}__inter_mean"],
                "shuffle_mean": arrays[f"pair__{label}__shuffle_mean"],
                "inter_band_mean": arrays[f"pair__{label}__inter_band_mean"],
                "inter_band_limits":
                    arrays[f"pair__{label}__inter_band_limits"],
                "shuffle_band_mean":
                    arrays[f"pair__{label}__shuffle_band_mean"],
                "shuffle_band_sd": arrays[f"pair__{label}__shuffle_band_sd"],
                "intra_band_mean": {
                    region: arrays[f"intra__{region}__band_mean"]
                    for region in (region_a, region_b)
                    if f"intra__{region}__band_mean" in arrays},
            }
            groups.setdefault(label, []).append(entry)
        log.append({"dataset": dataset, "status": "included",
                    "pairs": metadata["pairs"],
                    "n_trials": metadata["n_trials"],
                    "tastes": metadata["tastes"]})
        print(f"  Loaded {dataset}: {', '.join(metadata['pairs'])}")
    return groups, reference, log


def save_figure(fig, save_base):
    fig.savefig(f"{save_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{save_base}.svg", dpi=300, bbox_inches="tight")
    plt.close(fig)


def shade_epochs(ax):
    for color, (_, start, end) in zip(EPOCH_COLORS, pc.EPOCHS):
        ax.axvspan(start * 1000, end * 1000, color=color, alpha=0.35,
                   linewidth=0, zorder=0)


def band_title(band):
    name, low, high = pc.PHASE_BANDS[band]
    return f"{name} ({low}-{high} Hz)"


def plot_spectrogram(save_base, label, sessions, reference):
    time_ms = reference["relative_time"] * 1000
    freq_vec = reference["freq_vec"]
    inter = np.mean([s["inter_mean"] for s in sessions], axis=0)
    shuffle = np.mean([s["shuffle_mean"] for s in sessions], axis=0)
    panels = [(f"{label} inter-region", inter, "viridis", 0, None),
              ("Trial shuffle", shuffle, "viridis", 0, None),
              ("Inter-region minus shuffle", inter - shuffle, "RdBu_r",
               None, None)]
    vmax = max(inter.max(), shuffle.max())
    diff_lim = np.abs(inter - shuffle).max()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, (title, values, cmap, _, _) in zip(axes, panels):
        if cmap == "RdBu_r":
            limits = dict(vmin=-diff_lim, vmax=diff_lim)
        else:
            limits = dict(vmin=0, vmax=vmax)
        mesh = ax.pcolormesh(time_ms, freq_vec, values, shading="nearest",
                             cmap=cmap, rasterized=True, **limits)
        fig.colorbar(mesh, ax=ax)
        ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
        ax.set_xlim(np.array(pc.PLOT_WINDOW_S) * 1000)
        ax.set_title(title)
        ax.set_xlabel("Time from taste delivery (ms)")
    axes[0].set_ylabel("Frequency (Hz)")
    fig.suptitle(f"Grand average phase coherence, {label} "
                 f"(n = {len(sessions)} sessions)")
    fig.tight_layout()
    save_figure(fig, save_base)


def evoked_values(sessions, reference):
    """{measure: sessions x bands} of mean coherence in the evoked window."""
    mask = pc.time_mask(reference["relative_time"], pc.EVOKED_WINDOW_S)
    values = {
        "Inter-region": np.array(
            [s["inter_band_mean"][:, mask].mean(axis=-1) for s in sessions]),
        "Shuffle": np.array(
            [s["shuffle_band_mean"][:, mask].mean(axis=-1)
             for s in sessions]),
    }
    regions = sorted({r for s in sessions for r in s["intra_band_mean"]})
    for region in regions:
        rows = [s["intra_band_mean"][region][:, mask].mean(axis=-1)
                for s in sessions if region in s["intra_band_mean"]]
        if rows:
            values[f"Intra {region}"] = np.array(rows)
    return values


def plot_evoked_comparison(save_base, label, sessions, reference):
    values = evoked_values(sessions, reference)
    measures = list(values)
    n_bands = len(pc.PHASE_BANDS)
    width = 0.8 / len(measures)
    colors = plt.get_cmap("tab10")(np.arange(len(measures)))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(2 + 1.6 * n_bands, 5))
    for index, (measure, color) in enumerate(zip(measures, colors)):
        positions = np.arange(n_bands) + (index - (len(measures) - 1) / 2) \
            * width
        data = values[measure]
        box = ax.boxplot([data[:, band] for band in range(n_bands)],
                         positions=positions, widths=width * 0.85,
                         patch_artist=True, showfliers=False,
                         medianprops=dict(color="k"))
        for patch in box["boxes"]:
            patch.set(facecolor=color, alpha=0.5)
        for band in range(n_bands):
            ax.scatter(positions[band] + rng.uniform(-0.2, 0.2, len(data))
                       * width, data[:, band], s=12, color="k", alpha=0.6,
                       zorder=3)
        ax.plot([], [], color=color, linewidth=8, alpha=0.5, label=measure)
    ax.set_xticks(np.arange(n_bands))
    ax.set_xticklabels([band_title(b).replace(" (", "\n(")
                        for b in range(n_bands)])
    ax.set_ylabel("Mean phase coherence, 0-2 s")
    ax.set_title(f"{label}: evoked phase coherence "
                 f"(n = {len(sessions)} sessions)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    save_figure(fig, save_base)


def plot_fraction_above_shuffle(save_base, label, sessions, reference):
    time_ms = reference["relative_time"] * 1000
    above = np.array([pc.above_shuffle(
        s["inter_band_mean"], s["shuffle_band_mean"], s["shuffle_band_sd"])
        for s in sessions])
    fraction = above.mean(axis=0)
    fig, axes = plt.subplots(len(pc.PHASE_BANDS), 1, sharex=True,
                             sharey=True, figsize=(8, 2 * len(pc.PHASE_BANDS)))
    for band, ax in enumerate(axes):
        ax.plot(time_ms, fraction[band], color="k")
        ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(band_title(band), fontsize=10)
    axes[len(axes) // 2].set_ylabel("Fraction of sessions")
    axes[-1].set_xlim(np.array(pc.PLOT_WINDOW_S) * 1000)
    axes[-1].set_xlabel("Time from taste delivery (ms)")
    fig.suptitle(f"{label}: sessions with coherence > shuffle mean + "
                 f"{pc.SHUFFLE_SD_THRESHOLD} SD (n = {len(sessions)})")
    fig.tight_layout()
    save_figure(fig, save_base)


def plot_change_from_baseline(save_base, label, sessions, reference):
    time_ms = reference["relative_time"] * 1000
    deviation = np.array([pc.deviation_from_baseline(
        s["inter_band_mean"], s["inter_band_limits"], reference["step"])
        for s in sessions])            # sessions x bands x time
    n_bands = len(pc.PHASE_BANDS)
    fig, axes = plt.subplots(2, n_bands, sharex=True,
                             figsize=(4 * n_bands, 5.5), squeeze=False)
    cmap = matplotlib.colors.ListedColormap(["#3B4CC0", "#EEEEEE", "#B40426"])
    for band in range(n_bands):
        ax = axes[0, band]
        ax.pcolormesh(time_ms, np.arange(len(sessions)), deviation[:, band],
                      cmap=cmap, vmin=-1.5, vmax=1.5, shading="nearest",
                      rasterized=True)
        ax.axvline(0, color="k", linestyle="--", linewidth=1)
        ax.set_title(band_title(band), fontsize=10)
        ax = axes[1, band]
        shade_epochs(ax)
        ax.plot(time_ms, (deviation[:, band] > 0).mean(axis=0),
                color="#B40426", label="Increase")
        ax.plot(time_ms, (deviation[:, band] < 0).mean(axis=0),
                color="#3B4CC0", label="Decrease")
        ax.plot(time_ms, (deviation[:, band] != 0).mean(axis=0),
                color="k", linewidth=2, label="Any change")
        ax.axvline(0, color="k", linestyle="--", linewidth=1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Time from taste delivery (ms)")
    axes[0, 0].set_yticks(np.arange(len(sessions)))
    axes[0, 0].set_yticklabels([s["dataset"] for s in sessions], fontsize=6)
    axes[1, 0].set_ylabel("Fraction of sessions")
    axes[1, -1].legend(fontsize=8, loc="upper right")
    axes[0, 0].set_xlim(np.array(pc.PLOT_WINDOW_S) * 1000)
    fig.suptitle(
        f"{label}: lasting change of phase coherence from each session's "
        f"baseline (red = increase, blue = decrease; shaded epochs: "
        f"{', '.join(name for name, _, _ in pc.EPOCHS)})", fontsize=11)
    fig.tight_layout()
    save_figure(fig, save_base)


def plot_intra_region(save_base, label, sessions, reference):
    regions = sorted({r for s in sessions for r in s["intra_band_mean"]})
    if not regions:
        print(f"  No intra-region values for {label} "
              f"(each region needs 2+ approved channels)")
        return
    time_ms = reference["relative_time"] * 1000
    n_bands = len(pc.PHASE_BANDS)
    fig, axes = plt.subplots(n_bands, len(regions), sharex=True, sharey=True,
                             figsize=(5 * len(regions), 2 * n_bands),
                             squeeze=False)
    for col, region in enumerate(regions):
        values = np.array([zscore_time(s["intra_band_mean"][region])
                           for s in sessions if region in
                           s["intra_band_mean"]])
        for band in range(n_bands):
            ax = axes[band, col]
            ax.plot(time_ms, values[:, band].T, color="grey", alpha=0.5,
                    linewidth=0.7)
            ax.plot(time_ms, values[:, band].mean(axis=0), color="k",
                    linewidth=2)
            ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
            if col == 0:
                ax.set_ylabel(f"{band_title(band)}\nz-score", fontsize=9)
        axes[0, col].set_title(f"{region} (n = {len(values)} sessions)")
        axes[-1, col].set_xlabel("Time from taste delivery (ms)")
    axes[0, 0].set_xlim(np.array(pc.PLOT_WINDOW_S) * 1000)
    fig.suptitle(f"Intra-region phase coherence ({label} sessions), "
                 f"z-scored within session")
    fig.tight_layout()
    save_figure(fig, save_base)


def epoch_table(label, sessions, reference):
    """Rows of raw mean coherence per session/band/measure/window."""
    relative_time = reference["relative_time"]
    windows = [("evoked", *pc.EVOKED_WINDOW_S)] + list(pc.EPOCHS)
    rows = []
    for s in sessions:
        measures = {"inter_region": s["inter_band_mean"],
                    "shuffle": s["shuffle_band_mean"]}
        for region, values in s["intra_band_mean"].items():
            measures[f"intra_{region}"] = values
        for measure, values in measures.items():
            for window, start, end in windows:
                means = values[:, pc.time_mask(
                    relative_time, (start, end))].mean(axis=-1)
                for band, value in enumerate(means):
                    name, low, high = pc.PHASE_BANDS[band]
                    rows.append({
                        "pair": label, "dataset": s["dataset"],
                        "band": name, "band_hz": f"{low}-{high}",
                        "measure": measure, "window": window,
                        "window_s": f"{start:g} to {end:g}",
                        "mean_coherence": float(value)})
    return rows


def plot_epochs(save_base, label, sessions, reference):
    relative_time = reference["relative_time"]
    measures = {"Inter-region": [zscore_time(s["inter_band_mean"])
                                 for s in sessions]}
    for region in sorted({r for s in sessions for r in s["intra_band_mean"]}):
        measures[f"Intra {region}"] = [
            zscore_time(s["intra_band_mean"][region]) for s in sessions
            if region in s["intra_band_mean"]]
    n_bands = len(pc.PHASE_BANDS)
    fig, axes = plt.subplots(n_bands, len(measures), sharey=True,
                             figsize=(4 * len(measures), 2.2 * n_bands),
                             squeeze=False)
    names = [name for name, _, _ in pc.EPOCHS]
    for col, (measure, values) in enumerate(measures.items()):
        means = [pc.epoch_means(v, relative_time) for v in values]
        for band in range(n_bands):
            ax = axes[band, col]
            data = [[m[name][band] for m in means] for name in names]
            box = ax.boxplot(data, patch_artist=True, showfliers=False,
                             medianprops=dict(color="k"))
            for patch, color in zip(box["boxes"], EPOCH_COLORS):
                patch.set(facecolor=color)
            ax.axhline(0, color="k", linestyle="--", alpha=0.5)
            ax.set_xticks(np.arange(1, len(names) + 1))
            ax.set_xticklabels(names if band == n_bands - 1 else [],
                               rotation=30)
            if col == 0:
                ax.set_ylabel(f"{band_title(band)}\nz-score", fontsize=9)
        axes[0, col].set_title(f"{measure} (n = {len(values)})")
    fig.suptitle(f"{label}: phase coherence by epoch (z-scored within "
                 f"session)")
    fig.tight_layout()
    save_figure(fig, save_base)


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
        help="Combine only this dataset path; may be provided multiple "
             "times. Overrides --data-list.")
    parser.add_argument(
        "--output-dir", default=DEFAULT_GRAND_AVERAGE_DIR,
        help="Folder the results go in (a phase_coherence subfolder is "
             "created).")
    args = parser.parse_args()

    data_dirs = get_dataset_dirs(args.dataset, args.data_list)
    groups, reference, log = collect(data_dirs)
    out_dir = os.path.join(args.output_dir, pc.PHASE_COHERENCE_FOLDER)
    os.makedirs(out_dir, exist_ok=True)

    for label, sessions in sorted(groups.items()):
        print(f"\n{label}: {len(sessions)} session(s)")
        base = os.path.join(out_dir, label)
        plot_spectrogram(f"{base}_grand_average_coherence_spectrogram",
                         label, sessions, reference)
        plot_evoked_comparison(f"{base}_evoked_coherence_comparison",
                               label, sessions, reference)
        plot_fraction_above_shuffle(f"{base}_fraction_above_shuffle",
                                    label, sessions, reference)
        plot_change_from_baseline(f"{base}_change_from_baseline",
                                  label, sessions, reference)
        plot_intra_region(f"{base}_intra_region_coherence",
                          label, sessions, reference)
        plot_epochs(f"{base}_epoch_coherence", label, sessions, reference)
        rows = epoch_table(label, sessions, reference)
        with open(f"{base}_phase_coherence_summary.csv", "w",
                  newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"  Figures and summary saved to {out_dir}")

    with open(os.path.join(out_dir, "phase_coherence_sessions.json"),
              "w") as f:
        json.dump(log, f, indent=2)

    failed = [entry for entry in log if entry["status"] != "included"]
    if not groups:
        print("\nNo sessions could be combined.")
        sys.exit(1)
    if any(entry["status"] == "failed" for entry in failed):
        print(f"\n{sum(e['status'] == 'failed' for e in failed)} "
              f"dataset(s) failed:")
        for entry in failed:
            if entry["status"] == "failed":
                print(f"  {entry['dataset']}: {entry['reason']}")
        sys.exit(1)


if __name__ == "__main__":
    main()
