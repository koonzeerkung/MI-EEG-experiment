OUTPUTS OF THE FORMER TUTORIAL (tutorial/ was removed on 2026-11-14)
==========================================================================

The tutorial scripts were folded into the pipeline; their outputs are kept here.
The notes in notes/ describe each former script and still explain these files.

former script              now                          outputs kept here
step1_explore.py           (exploration only)           1_sensors.png 2_raw_10s.png 3_psd.png
                                                        4_alpha_check.png 5_emotiv_vs_motor.png
                                                        file_scan.csv
common.py                  eegpipe/preprocess.py        -
step2_preprocess.py        eegpipe/build_data.py        6_psd_before_after.png 7_one_trial.png
                           (python main.py --build-data; data/epochs.npz is bit-identical)
step3_signal_check.py      artefact mask in             8_tmaps.png 9_erd.png 10_eye_check.png
                           eegpipe/build_data.py        noisy_channels.csv
plot_emotiv_channels.py    -                            emotiv_channels_S001R04_0-20s.png
export_events.py           -                            events_all.csv events_S001R04.txt
step4_experiment.py        TangentSpace/, EEGNet/ and   step4_results.csv step4_summary.txt
                           main.py (data.channels,      step4_eegnet*.log run_eegnet*.sh
                           data.band settings)
step4b_calibration.py      - (not ported)               step4b_calibration.csv step4b_summary.txt
step5_final_model.py       main.py experiment "final"   models/ts_*_nofrontal.joblib + .json

Key findings (details in notes/):
  - left vs right imagery on the 14 Emotiv channels is weak (|t| about 4,
    step3); the tangent-space baseline reaches 60 % balanced accuracy
  - EEGNet on 1-40 Hz with frontal channels reaches 79 %, but frontal
    channels alone give 77 %: eye movements toward the target, not imagery;
    hence the pipeline defaults (no frontal channels, 8-30 Hz, 0.5-4 s)
  - EA from one calibration run only (step4b): 58.8 % instead of 60 %
