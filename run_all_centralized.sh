#!/usr/bin/env bash
cd ~/thesis-project && source venv/bin/activate
mkdir -p results_centralized logs_centralized
run () { name="$1"; shift; echo "=== $(date) START $name"; \
  python train_centralized.py "$@" 2>&1 | tee "logs_centralized/${name}.txt"; echo "=== $(date) END $name"; }
run hybridneuro_imagenet_std    --model hybridneuro   --preprocess imagenet_std
run resnet50_imagenet_std       --model resnet50      --preprocess imagenet_std
run resnet50_cbam_imagenet_std  --model resnet50_cbam --preprocess imagenet_std
run hybridneuro_keras           --model hybridneuro   --preprocess keras
run resnet50_keras              --model resnet50      --preprocess keras
run resnet50_cbam_keras         --model resnet50_cbam --preprocess keras
run hybridneuro_keras_cw        --model hybridneuro   --preprocess keras --class_weights
run hybridneuro_imagenet_std_cw --model hybridneuro   --preprocess imagenet_std --class_weights
