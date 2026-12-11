#!/bin/bash
# Runs every notebook of freesound/plan.md, one after the other, from the root of the repository.
# Needs: data/freesound/ (sounds_all.csv + mp3), cache/sound_windows.npz, cache/colleague_windows.npz,
# data/own_recordings/teammates/, models/beats/, models/clap_fine_tuned/all_public.pt,
# .secrets/freesound_key (for the two downloads of plans D and E).
# A stopped run can be started again: finished trainings and caches are kept.
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs
run() {
    echo "=== $1 started $(date)"
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$1.ipynb"
    echo "=== $1 ended $(date) (exit $?)"
}

# network, in parallel with the GPU: the similarity set (plan E), then every described sound (plan D)
(python freesound/download_similar.py > logs/freesound_similar.log 2>&1 \
    && python freesound/download_described.py > logs/freesound_described.log 2>&1) &
network=$!

run freesound
run shared_beats
run shared_clap
wait $network
echo "=== downloads done $(date)"
run clap_descriptions
run freesound
echo "=== all done $(date)"
