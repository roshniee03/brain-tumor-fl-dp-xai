#!/usr/bin/env bash
cd ~/thesis-project && source venv/bin/activate
for s in 1 2; do
  for m in resnet50 resnet50_cbam hybridneuro; do
    echo "=== $(date) START ${m}_keras_s${s}"
    python train_centralized.py --model $m --preprocess keras --seed $s 2>&1 | tail -4
    echo "=== $(date) END ${m}_keras_s${s}"
  done
done
