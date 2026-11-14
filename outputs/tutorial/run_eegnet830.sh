#!/bin/bash
# EEGNet on 8-30 Hz input: does EEGNet's extra accuracy come from slow (<8 Hz) activity?
set -e
cd /home/zeer/MirinEEG
conda run --no-capture-output -n eeg python tutorial/step4_experiment.py --models eegnet830 --tasks lr lrf lrfr --versions nofrontal
conda run --no-capture-output -n eeg python tutorial/step4_experiment.py --models eegnet830 --tasks lr --versions all14 late
echo ALL_DONE_830
