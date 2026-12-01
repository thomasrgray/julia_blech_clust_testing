"""Tests for the phase-coherence calculations (lfp_phase_coherence.py)."""
import os

import numpy as np
import pytest

import lfp_phase_coherence as pc

FS = 1000
TIMING = {"pre_stim_s": 1.0, "post_stim_s": 1.0, "total_s": 2.0, "fs": FS}


def sine_trials(n_trials, freq, phases, n_samples=2000, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / FS
    return np.array([np.sin(2 * np.pi * freq * t + phase)
                     + noise * rng.standard_normal(n_samples)
                     for phase in phases])


def params(step_seconds=0.01):
    return pc.make_phase_stft_params(TIMING, step_seconds,
                                     epoch_seconds=None)


class TestStft:
    def test_matches_ephys_data_calc_stft(self):
        from lfp_common import ephys_data
        trials = sine_trials(3, 10, [0, 1, 2], noise=0.5)
        stft_params = params()
        freqs, times, stft = pc.stft_trials(trials, stft_params)
        for trial, ours in zip(trials, stft):
            ref_f, ref_t, ref = ephys_data.ephys_data.calc_stft(
                trial, **stft_params)
            np.testing.assert_allclose(freqs, ref_f)
            np.testing.assert_allclose(times, ref_t)
            np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-9)

    def test_frequency_and_step(self):
        freqs, times, _ = pc.stft_trials(sine_trials(1, 10, [0]), params())
        assert freqs.max() < pc.PHASE_MAX_FREQ_HZ
        assert np.allclose(np.diff(freqs), 2)          # 500-sample window
        assert np.allclose(np.diff(times), 0.01)

    def test_first_five_seconds_of_epoch(self):
        long_epoch = {"pre_stim_s": 2.0, "post_stim_s": 5.0,
                      "total_s": 7.0, "fs": FS}
        assert pc.make_phase_stft_params(long_epoch)["time_range_tuple"] \
            == (0, 5.0)
        # Shorter epochs are used whole
        assert pc.make_phase_stft_params(TIMING)["time_range_tuple"] == (
            0, 2.0)

    def test_bad_step_rejected(self):
        with pytest.raises(ValueError):
            pc.make_phase_stft_params(TIMING, 0.0)

    def test_unit_phase(self):
        _, _, unit = pc.channel_phase(sine_trials(2, 10, [0, 1]), params())
        assert unit.dtype == np.complex64
        assert np.allclose(np.abs(unit), 1, atol=1e-5)


class TestCoherence:
    def test_constant_lag_gives_full_coherence(self):
        phases = np.random.default_rng(1).uniform(-np.pi, np.pi, 20)
        a = sine_trials(20, 10, phases)
        b = sine_trials(20, 10, phases - 0.7)
        _, _, ua = pc.channel_phase(a, params())
        _, _, ub = pc.channel_phase(b, params())
        freqs, _, _ = pc.stft_trials(a[:1], params())
        row = np.flatnonzero(freqs == 10)[0]
        assert np.all(pc.phase_coherence(ua, ub)[row, 20:-20] > 0.99)
        lag = pc.mean_phase_difference(ua, ub)[row, 20:-20]
        assert np.allclose(lag, 0.7, atol=0.02)

    def test_random_lag_gives_low_coherence(self):
        rng = np.random.default_rng(2)
        phases = rng.uniform(-np.pi, np.pi, 200)
        a = sine_trials(200, 10, phases)
        b = sine_trials(200, 10, rng.uniform(-np.pi, np.pi, 200))
        _, _, ua = pc.channel_phase(a, params())
        _, _, ub = pc.channel_phase(b, params())
        assert np.median(pc.phase_coherence(ua, ub)) < 0.15

    def test_bootstrap_matches_explicit_resampling(self):
        rng = np.random.default_rng(3)
        ua = np.exp(1j * rng.uniform(-np.pi, np.pi, (15, 4, 6))).astype(
            np.complex64)
        ub = np.exp(1j * rng.uniform(-np.pi, np.pi, (15, 4, 6))).astype(
            np.complex64)
        indices = pc.bootstrap_indices(15, 7, rng)
        boot = pc.bootstrap_coherence(ua, ub, indices, n_jobs=3)
        expected = np.stack([pc.phase_coherence(ua[i], ub[i])
                             for i in indices])
        np.testing.assert_allclose(boot, expected, rtol=1e-4, atol=1e-5)

    def test_shuffle_pairs_resampled_a_with_ordered_b(self):
        rng = np.random.default_rng(4)
        ua = np.exp(1j * rng.uniform(-np.pi, np.pi, (10, 3, 5))).astype(
            np.complex64)
        ub = np.exp(1j * rng.uniform(-np.pi, np.pi, (10, 3, 5))).astype(
            np.complex64)
        indices = pc.bootstrap_indices(10, 5, rng)
        boot = pc.bootstrap_shuffle_coherence(ua, ub, indices, n_jobs=2)
        expected = np.stack([pc.phase_coherence(ua[i], ub) for i in indices])
        np.testing.assert_allclose(boot, expected, rtol=1e-4, atol=1e-5)

    def test_shuffle_destroys_trial_locked_coherence(self):
        rng = np.random.default_rng(5)
        phases = rng.uniform(-np.pi, np.pi, 100)
        _, _, ua = pc.channel_phase(sine_trials(100, 10, phases), params())
        _, _, ub = pc.channel_phase(sine_trials(100, 10, phases - 0.3),
                                    params())
        indices = pc.bootstrap_indices(100, 20, rng)
        inter = pc.bootstrap_coherence(ua, ub, indices).mean()
        shuffle = pc.bootstrap_shuffle_coherence(ua, ub, indices).mean()
        assert inter > 0.9 > 0.3 > shuffle


class TestChannelSelection:
    def test_picks_channel_closest_to_region_mean(self):
        phases = np.zeros(10)
        channels = [sine_trials(10, 10, phases - 0.4),
                    sine_trials(10, 10, phases),
                    sine_trials(10, 10, phases + 0.4)]
        index, distances = pc.select_representative_channel(
            channels, params())
        assert index == 1
        assert distances.shape == (3,)

    def test_single_channel(self):
        index, _ = pc.select_representative_channel(
            [sine_trials(5, 10, np.zeros(5))], params())
        assert index == 0


class TestBandsAndBaseline:
    def test_band_membership_uses_integer_frequency(self):
        freqs = np.arange(0, 100, 2.0)
        masks = pc.band_frequency_masks(freqs)
        theta, alpha, beta, low_gamma, high_gamma = (
            freqs[m].tolist() for m in masks)
        assert theta == [4, 6]
        assert alpha == [8, 10, 12]
        assert beta[0] == 14 and beta[-1] == 28
        assert low_gamma[0] == 30 and low_gamma[-1] == 68
        assert high_gamma[0] == 70 and high_gamma[-1] == 98

    def test_band_average_axis(self):
        freqs = np.arange(0, 100, 2.0)
        values = np.ones((7, len(freqs), 11))
        out = pc.band_average(values, freqs)
        assert out.shape == (7, len(pc.PHASE_BANDS), 11)

    def test_baseline_limits(self):
        time = np.linspace(-1, 1, 201)
        boot = np.random.default_rng(6).uniform(0, 1, (500, 2, 201))
        limits = pc.baseline_limits(boot, time)
        assert limits.shape == (2, 2)
        assert np.all(limits[:, 0] < 0.1) and np.all(limits[:, 1] > 0.9)

    def test_deviation_drops_short_runs(self):
        step = 0.01                                  # 10 bins = 100 ms
        mean = np.full((1, 60), 0.5)
        mean[0, 5:8] = 0.9                           # 30 ms: dropped
        mean[0, 20:35] = 0.9                         # 150 ms: kept
        mean[0, 40:55] = 0.1                         # 150 ms decrease: kept
        deviation = pc.deviation_from_baseline(
            mean, np.array([[0.4, 0.6]]), step)
        assert not deviation[0, 5:8].any()
        assert (deviation[0, 20:35] == 1).all()
        assert (deviation[0, 40:55] == -1).all()
        assert deviation[0, :5].sum() == 0

    def test_adjacent_increase_and_decrease_form_one_run(self):
        # As in the original: 60 ms up + 60 ms down = one 120 ms run, kept
        mean = np.full((1, 30), 0.5)
        mean[0, 0:6] = 0.9
        mean[0, 6:12] = 0.1
        deviation = pc.deviation_from_baseline(
            mean, np.array([[0.4, 0.6]]), 0.01)
        assert (deviation[0, 0:6] == 1).all()
        assert (deviation[0, 6:12] == -1).all()

    def test_run_reaching_the_end_is_kept(self):
        # As in the original: a run ending at the last time point is never
        # recorded as a run, so it is never removed even when short
        mean = np.full((1, 30), 0.5)
        mean[0, 27:] = 0.9                           # 30 ms, at the end
        deviation = pc.deviation_from_baseline(
            mean, np.array([[0.4, 0.6]]), 0.01)
        assert (deviation[0, 27:] == 1).all()

    def test_original_chunks(self):
        chunks = pc.original_chunks([0, 1, -1, 0, 1, 0, 1, 1])
        assert [c.tolist() for c in chunks] == [[1, 2], [4]]

    def test_contiguous_runs(self):
        assert pc.contiguous_runs([0, 1, 1, 0, -1, 0, 1]) == [
            (1, 3), (4, 5), (6, 7)]

    def test_above_shuffle(self):
        assert pc.above_shuffle(np.array([1.0, 0.5]), np.array([0.2, 0.2]),
                                np.array([0.1, 0.1])).tolist() == [True,
                                                                   False]

    def test_epoch_means(self):
        time = np.linspace(-1, 2, 301)
        means = pc.epoch_means(np.vstack([time, time]), time)
        assert set(means) == {name for name, _, _ in pc.EPOCHS}
        assert np.allclose(means["stim"], 0.15, atol=0.01)

    def test_canonical_region(self):
        assert pc.canonical_region(" gc ") == "GC"
        assert pc.pair_label("GC", "PC") == "GC-PC"


class TestSessionFilesToGrandAverage:
    """Step 5 saves a session file that Step 6 reads and plots."""

    @staticmethod
    def fake_session(data_dir, seed, with_intra=True):
        import phase_coherence_LFP as step5
        rng = np.random.default_rng(seed)
        freq_vec = np.arange(0, 100, 2.0)
        relative_time = np.arange(-2.0, 2.5, 0.01)
        n_f, n_t, n_b = len(freq_vec), len(relative_time), len(pc.PHASE_BANDS)

        def summary(level):
            return {"mean": np.full((n_f, n_t), level, np.float32),
                    "sd": np.full((n_f, n_t), 0.01, np.float32),
                    "band_mean": (level + 0.01 * rng.standard_normal(
                        (n_b, n_t))).astype(np.float32),
                    "band_sd": np.full((n_b, n_t), 0.01, np.float32),
                    "band_limits": np.tile([level - 0.05, level + 0.05],
                                           (n_b, 1)).astype(np.float32)}

        arrays = {"freq_vec": freq_vec, "relative_time": relative_time,
                  "phase_hist_edges": np.linspace(-np.pi, np.pi, 31),
                  "phase_hist_time": relative_time[::10]}
        label = "GC-PC"
        for key, value in summary(0.4).items():
            arrays[f"pair__{label}__inter_{key}"] = value
        for key, value in summary(0.07).items():
            arrays[f"pair__{label}__shuffle_{key}"] = value
        if with_intra:
            for key, value in summary(0.8).items():
                arrays[f"intra__PC__{key}"] = value
        arrays[f"pair__{label}__point"] = arrays[
            f"pair__{label}__inter_mean"]
        arrays[f"pair__{label}__phase_diff_mean"] = np.zeros((n_f, n_t))
        arrays[f"pair__{label}__phase_hist"] = rng.integers(
            0, 5, (n_b, 30, len(relative_time[::10])))
        arrays[f"pair__{label}__evoked_phase_hist"] = rng.integers(
            0, 5, (n_b, 30))
        metadata = {"dataset": os.path.basename(data_dir), "pairs": [label],
                    "n_trials": 50, "tastes": ["A", "B"],
                    "settings": {"step_seconds": 0.01}}
        out_dir = step5.save_session(str(data_dir), metadata, arrays)
        step5.plot_session(out_dir, metadata, arrays, 0.01)
        return out_dir

    def test_round_trip_and_plots(self, tmp_path):
        import grand_average_phase_coherence as step6
        dirs = []
        for seed, intra in [(1, True), (2, False)]:
            data_dir = tmp_path / f"session_{seed}"
            data_dir.mkdir()
            out_dir = self.fake_session(data_dir, seed, intra)
            assert any(name.endswith("_band_coherence.png")
                       for name in os.listdir(out_dir))
            dirs.append(str(data_dir))
        dirs.append(str(tmp_path / "missing_session"))
        groups, reference, log = step6.collect(dirs)
        assert list(groups) == ["GC-PC"]
        assert len(groups["GC-PC"]) == 2
        assert [entry["status"] for entry in log] == [
            "included", "included", "failed"]
        sessions = groups["GC-PC"]
        values = step6.evoked_values(sessions, reference)
        assert set(values) == {"Inter-region", "Shuffle", "Intra PC"}
        assert len(values["Intra PC"]) == 1          # one session has intra
        rows = step6.epoch_table("GC-PC", sessions, reference)
        assert {row["window"] for row in rows} == {
            "evoked"} | {name for name, _, _ in pc.EPOCHS}
        base = str(tmp_path / "GC-PC")
        step6.plot_spectrogram(base + "_s", "GC-PC", sessions, reference)
        step6.plot_evoked_comparison(base + "_e", "GC-PC", sessions,
                                     reference)
        step6.plot_fraction_above_shuffle(base + "_f", "GC-PC", sessions,
                                          reference)
        step6.plot_change_from_baseline(base + "_c", "GC-PC", sessions,
                                        reference)
        step6.plot_intra_region(base + "_i", "GC-PC", sessions, reference)
        step6.plot_epochs(base + "_p", "GC-PC", sessions, reference)
        assert os.path.exists(base + "_c.png")
