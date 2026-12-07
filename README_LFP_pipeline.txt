LFP SPECTROGRAM PIPELINE - READ ME
==================================

What this does
--------------
Takes the local field potentials (LFPs) of one or more recording sessions and
produces, for every brain region and every taste:

  * a check of which LFP channels are usable,
  * artifact-free copies of the LFP trials,
  * spectrograms and power spectra for each session,
  * grand averages across sessions,
  * phase coherence between regions (e.g. GC-PC), per session and across
    sessions, following Mahmood et al. (2023).

All times are aligned to stimulus (taste) delivery, which is 0 ms on every
plot. Any number of tastes and regions is supported
Your original recordings and HDF5 files are never changed.


Before you start
----------------
1. Open a terminal and activate the blech_clust conda environment
   (the one where blech_clust itself runs).
2. Go to the blech_clust folder. Run every command below from there:
       cd /path/to/blech_clust
   If you get "No module named blech_clust", the folder that CONTAINS
   blech_clust must be on your Python path:
       export PYTHONPATH=/path/to/folder_containing_blech_clust
3. Each session ("dataset") needs to be a folder that already went through
   blech_clust (blech_exp_info, blech_init, ...). It must contain:
     - one *.h5 file   (the recording; the parsed LFPs are stored in it as
                        /Parsed_LFP. If they are missing, the first script
                        you run will extract them, which needs the raw
                        amp-*.dat files and trial_info_frame.csv in the
                        folder and can take a while)
     - one *.info file (taste names, dig-in names, electrode-to-region layout)
     - one *.params file (spike_array_durations = [ms before, ms after] the
                        stimulus; this is how the plots know where 0 is)
     - trial_info_frame.csv (when the LFPs are extracted, this is what cuts
                        the recording into trials around each taste delivery)
   "Traditional" (non one-file) data formats are not supported.


Note on long commands
---------------------
Some examples below are split over several lines with a backslash (\) at the
end of the line. The backslash must be the VERY LAST character on the line
(no space after it), or the shell will not join the lines and you will get
"unrecognized arguments". If in doubt, type the whole command on one line.


Where the information comes from
--------------------------------
  Which taste / dig-in each trial belongs to ... trial_info_frame.csv, used
                                                once when the LFPs are first
                                                extracted into the .h5
  LFP data, one array per taste dig-in ........ .h5  (/Parsed_LFP)
  Taste names ................................. .info (taste_params)
  Which electrode is in which region .......... .info (electrode_layout)
  Time of stimulus delivery in each trial ..... .params (spike_array_durations)
Tastes are matched to LFP arrays by dig-in name, so different taste names,
different dig-in order, or more than four tastes all work.


Telling the scripts which datasets to use
-----------------------------------------
Option A - one or a few datasets, typed on the command line:
    --dataset /full/path/to/session_folder
    (repeat it for more sessions:  --dataset /path/a --dataset /path/b)
Option B - a list file: a plain text file with one session folder per line:
    /full/path/to/session_one
    /full/path/to/session_two
  used with   --data-list /full/path/to/my_list.txt
If you give neither, a dialog opens and asks whether to pick dataset folder(s)
(one at a time, with "Add another?" after each) or a data-list .txt file.
Without a display (e.g. over ssh) the dialog can't open, so give --dataset or
--data-list there.


THE STEPS - run them in this order
-----------------------------------

STEP 1  validate_LFP_data.py   (run once per session, first)
    python validate_LFP_data.py --dataset /path/to/session
    python validate_LFP_data.py --data-list /path/to/my_list.txt
  What it does: assigns each LFP channel to a region, flags bad channels
  (flat, noisy, NaN, very different from other channels in the same region),
  and compares tastes with each other (review only, nothing is removed).
  Look at the output before going on:
    <session>/LFP_channel_check/LFP_channel_validation.txt  (readable report)
    <session>/LFP_channel_check/*.png  (voltage plots; check the approved
                                        channels look sensible)
    lfp_channel_validation.csv and lfp_validation_report.json (same data)
  The approved channels are what all later steps use. If a taste is marked
  REVIEW, look at it, then decide whether to exclude it in Step 2.

STEP 2  remove_lfp_artifacts.py   (after Step 1)
    python remove_lfp_artifacts.py --dataset /path/to/session
    python remove_lfp_artifacts.py --data-list /path/to/my_list.txt
  What it does: for each taste, drops trials that look like artifacts (using
  only the approved channels) and saves the cleaned trials to
    <session>/cleaned_LFP_artifacts/
  Steps 3, 4 and 5 need this folder, and stop with a message if it is missing.
  Optional: --mad-threshold 3   (default 3; lower removes more trials)

  EXCLUDING A TASTE from the plots (by taste name):
    python remove_lfp_artifacts.py --dataset /path/to/session_folder \
        --exclude-taste session_folder_name:Quinine
  - The part before the colon is the session FOLDER NAME (the last part of
    its path, not the whole path); after it is the taste name exactly as in
    the .info file (capital letters do not matter).
  - Repeat the option to exclude several tastes or sessions.
  - If two dig-ins share one taste name, both are excluded.
  - You can use a taste's index number instead of its name (0 is the first
    taste in the list printed at the start of the run, e.g. :1).
  - A misspelled name stops that session with a message listing its tastes.
  - The excluded taste is still cleaned and saved; it is only skipped by
    Steps 3 and 4. To change exclusions, re-run Step 2 (with the new
    --exclude-taste choices), then re-run Steps 3 and 4.

STEP 3  plot_LFP_spectrogram.py   (after Step 2)
    python plot_LFP_spectrogram.py --dataset /path/to/session
    python plot_LFP_spectrogram.py --data-list /path/to/my_list.txt \
        --output-dir /path/for/validation_json
  What it does: computes spectrograms of the cleaned trials, and for each
  region saves into <session>/LFP_analyses/ :
    <session>_<region>_STFT_spectrogram.png/.svg
         one panel per taste, 0 ms = taste delivery (red dashed line)
    <session>_<region>_power_spectrum_0-35Hz_by_taste.png/.svg
         power before (dashed) and after (solid) taste delivery, per taste
    <session>_STFT_data.pkl   the underlying numbers
  Power is z-scored against each trial's own pre-stimulus baseline.
  Also writes lfp_region_validation.json into --output-dir.

STEP 4  grand_average_LFP.py   (after Step 2; needs 2 or more sessions to be
                                useful, but works with 1)
    python grand_average_LFP.py --data-list /path/to/my_list.txt \
        --output-dir /path/for/results
  What it does: averages across all the sessions you give it and saves, in
  --output-dir, for each region:
    grand_average_<region>_power_spectrum.png/.svg
    grand_average_<region>_spectrogram.png/.svg  (one panel per taste)
  Tastes are combined across sessions BY NAME, so spell each taste the same in
  every session's .info file. Sessions with a different epoch length or
  sampling rate cannot be averaged and are skipped with a message.
  Step 3 is not required for Step 4; they are independent.

STEP 5  phase_coherence_LFP.py   (after Step 2)
    python phase_coherence_LFP.py --dataset /path/to/session
    python phase_coherence_LFP.py --data-list /path/to/my_list.txt
  What it does: measures how consistently two regions' LFPs keep the same
  phase relationship from trial to trial, following the phase-coherence
  analysis of Mahmood et al. (2023, J. Neurosci. 43:386; code at
  github.com/abuzarmahmood/Mahmood_2023_BLA_GC, lfp_phase_coherence/updated).
  The cleaned trials of all tastes are pooled. For each region it uses ONE
  approved channel: the one whose phase is closest to the region's average.
  Coherence = | mean over trials of exp(i * (phase_A - phase_B)) |, from 0
  (random phase relationship) to 1 (identical on every trial), at every
  frequency (0-100 Hz) and every millisecond. 500 bootstrap resamples of
  trials give its spread, and two controls are computed the same way:
    shuffle       trials of one region paired with random trials of the
                  other (what coherence looks like with no trial-by-trial
                  coupling),
    intra-region  two random approved channels of the same region (needs 2+
                  approved channels in that region).
  Saves into <session>/LFP_analyses/phase_coherence/ :
    <session>_<A-B>_coherence_spectrogram.png/.svg
         coherence by frequency and time: A-B, shuffle, within each region
    <session>_<A-B>_band_coherence.png/.svg
         one panel per band (theta 3-8, alpha 8-13, beta 13-30, low gamma
         30-70, high gamma 70-100 Hz): coherence and shuffle (+/- 3 SD), the
         baseline range (red lines, -750 to -250 ms) and lasting (>= 100 ms)
         changes from baseline (yellow)
    <session>_<A-B>_phase_difference.png/.svg
         distribution of the phase difference A minus B over time, and
         during 0-2 s (polar plot). A peak away from 0 means one region
         consistently leads.
    <session>_phase_coherence.npz        the numbers Step 6 uses
    <session>_phase_coherence_summary.json  channels used, trial counts,
                                         settings
  Needs approved channels in at least 2 regions. Takes ~3 minutes and up to
  ~10 GB of memory per session. Options: --n-bootstrap (default 500),
  --seed (default 0; results are reproducible), --step-ms (default 1; e.g.
  5 is faster and uses less memory), --n-jobs (threads, default up to 8).

STEP 6  grand_average_phase_coherence.py   (after Step 5)
    python grand_average_phase_coherence.py --data-list /path/to/my_list.txt \
        --output-dir /path/for/results
  What it does: combines the Step 5 results (nothing is recomputed; each
  session counts once) and saves, in --output-dir/phase_coherence/, for each
  region pair:
    <A-B>_grand_average_coherence_spectrogram   mean over sessions: A-B,
                                                shuffle, and A-B minus shuffle
    <A-B>_evoked_coherence_comparison  mean coherence 0-2 s per band:
                                       inter-region vs intra-region vs
                                       shuffle, one point per session
    <A-B>_fraction_above_shuffle       fraction of sessions with coherence
                                       above shuffle mean + 3 SD, over time
    <A-B>_change_from_baseline         each session's lasting increases /
                                       decreases from its own baseline, and
                                       the fraction of sessions changed
    <A-B>_intra_region_coherence       within-region coherence over time
    <A-B>_epoch_coherence              coherence in the pre-stimulus
                                       (-500-0 ms), stimulus (0-300),
                                       identity (300-850) and palatability
                                       (850-1300 ms) epochs
    <A-B>_phase_coherence_summary.csv  the values behind these plots, one row
                                       per session/band/measure/time window
    phase_coherence_sessions.json      sessions included, skipped or failed
  Regions are matched across sessions ignoring capital letters (gc = GC).


Quick example (two sessions, one taste excluded in one of them)
---------------------------------------------------------------
    cd /path/to/blech_clust
    python validate_LFP_data.py --dataset /data/ratA_day1_240101_120000
    python validate_LFP_data.py --dataset /data/ratB_day1_240102_130000
    # read each LFP_channel_validation.txt, then:
    python remove_lfp_artifacts.py \
        --dataset /data/ratA_day1_240101_120000 \
        --dataset /data/ratB_day1_240102_130000 \
        --exclude-taste ratB_day1_240102_130000:Quinine
    python plot_LFP_spectrogram.py \
        --dataset /data/ratA_day1_240101_120000 \
        --dataset /data/ratB_day1_240102_130000 \
        --output-dir /data/lfp_results
    python grand_average_LFP.py \
        --dataset /data/ratA_day1_240101_120000 \
        --dataset /data/ratB_day1_240102_130000 \
        --output-dir /data/lfp_results
    python phase_coherence_LFP.py \
        --dataset /data/ratA_day1_240101_120000 \
        --dataset /data/ratB_day1_240102_130000
    python grand_average_phase_coherence.py \
        --dataset /data/ratA_day1_240101_120000 \
        --dataset /data/ratB_day1_240102_130000 \
        --output-dir /data/lfp_results


Re-running
----------
  * New or changed data in a session: re-run Steps 1-6 for it.
  * Changed only which tastes are excluded: re-run Step 2, then 3-6.
  * Only want to remake plots: re-run Step 3 and/or 4 (Step 2 must have been
    run on that session before). Step 6 only re-reads Step 5's results, so
    it is quick to re-run; Step 5 is the slow one.
  * Outputs are overwritten. Nothing in the original recording is touched.
  * If one session in a list fails, the others still run; the failed ones are
    listed at the end of the run and the script exits with an error.


Things worth knowing
--------------------
  * The pipeline assumes the LFPs were extracted at 1000 Hz (the blech_clust
    default). A WARNING is printed if the extraction settings say otherwise.
  * If the number of samples per trial does not match the .params
    spike_array_durations, the scripts stop with an error rather than plot
    mis-aligned data. Fix spike_array_durations in the .params file so it
    matches how the LFPs were extracted.
  * Regions come from the .info file. A channel whose electrode is in no
    region, or in more than one, is not used. Regions that are the same area
    under different names are merged with REGION_ALIASES in lfp_common.py
    (by default "rf1" is treated as "rf" and "oc" as "pc"). The merge is
    applied when channels are assigned to regions in Step 1, so every step
    (plots, phase-coherence pairs, grand averages) uses the merged name.
  * Quality thresholds (what counts as a bad channel, when a taste is
    flagged for review) are constants at the top of validate_LFP_data.py.
    They are heuristics: check them against your own recordings.
  * Baseline for the plots is 2 s to 0.25 s before delivery; "post-stimulus"
    is 0 to 1.75 s after (constants in lfp_common.py). The 0.25 s gap exists
    because the 500 ms analysis window would otherwise smear the response
    into the baseline.
  * Phase coherence (Steps 5-6) settings - frequency bands, baseline and
    evoked windows, epochs, bootstrap count - are constants at the top of
    lfp_phase_coherence.py, with where each comes from. They match the
    original code: the STFT covers the first 5 s of each trial (-2 to +3 s
    when delivery is 2 s in), the representative channel is chosen with
    ordinary (not circular) averages of the phase angles, and "lasting
    change" runs are found as in the original - an increase directly
    followed by a decrease counts as one run, and a run reaching the end of
    the time window is always kept. The differences from the original are:
    only approved channels and cleaned trials are used, random choices are
    seeded, results are saved next to the session instead of inside the
    HDF5, and the epoch plot adds inter-region coherence. Line noise (60 Hz) is shared by all
    channels and shows up as high coherence at 58-62 Hz, inside the low
    gamma band; check the coherence spectrograms for it.
  * Every script prints --help:   python validate_LFP_data.py --help


What each file is
-----------------
  validate_LFP_data.py      Step 1  channel/region/taste checks and reports
  remove_lfp_artifacts.py   Step 2  artifact-free trials, taste exclusion
  plot_LFP_spectrogram.py   Step 3  per-session spectrograms and spectra
  grand_average_LFP.py      Step 4  averages across sessions
  phase_coherence_LFP.py    Step 5  per-session phase coherence
  grand_average_phase_coherence.py
                            Step 6  phase coherence across sessions
  lfp_common.py             not run directly; code and settings shared by the
                            scripts (timing, taste names, STFT settings,
                            baseline normalisation, default paths)
  lfp_phase_coherence.py    not run directly; phase-coherence method and
                            settings shared by Steps 5 and 6
  tests/test_lfp_common.py, tests/test_remove_lfp_artifacts.py,
  tests/test_lfp_phase_coherence.py
                            automated tests (run with pytest)
  LFP_validation_pipeline_flowchart.jpg/.svg
                            one-page picture of the same pipeline


Troubleshooting
---------------
  "Missing .../artifact_removal_report.json. Run remove_lfp_artifacts.py first"
      -> do Step 2 for that session before Step 3 or 4.
  "Cannot work out where stimulus delivery falls in the LFP epochs"
      -> .params spike_array_durations does not match the stored LFP length.
  "has no matching taste in the .info file"
      -> a dig-in in the HDF5 is not listed in the .info taste_params
         dig_in_names.
  "Cannot exclude taste 'X'"
      -> misspelled taste name; the message lists the available names.
  "No module named blech_clust" / "No module named easygui"
      -> wrong environment, or PYTHONPATH not set (see "Before you start").
  A session is missing from the grand average
      -> read the run log: it was either skipped (different epoch/sampling
         rate, all tastes excluded) or listed as failed at the end.
  "needs approved channels in at least 2 regions" (Step 5)
      -> Step 1 approved channels in fewer than two regions; check that
         session's LFP_channel_validation.txt.
  "Missing ..._phase_coherence.npz. Run phase_coherence_LFP.py first"
      -> do Step 5 for that session before Step 6.
  No intra-region plot or values for a region
      -> that region has only 1 approved channel in those sessions.
