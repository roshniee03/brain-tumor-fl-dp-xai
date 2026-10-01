#!/usr/bin/env bash
cd ~/thesis-project && source venv/bin/activate
for s in 42 1 2; do
  for m in resnet50 resnet50_cbam hybridneuro; do
    echo "=== $(date) START k2f_${m}_s${s}"
    python kaggle_to_figshare.py --model $m --seed $s 2>&1 | tail -3
    echo "=== $(date) END k2f_${m}_s${s}"
  done
done
