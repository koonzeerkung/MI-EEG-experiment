#!/bin/bash
# remaining EEGNet runs after the no-frontal re-reference fix
set -e
cd /home/zeer/MirinEEG
py="conda run --no-capture-output -n eeg python tutorial/step4_experiment.py --models eegnet"
$py --versions nofrontal
$py --tasks lrfr --versions late
$py --tasks lr --versions frontal
echo ALL_DONE
