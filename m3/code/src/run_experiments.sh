#!/bin/bash

# Experiment 1: Segformer with efficientnet-b7 encoder for 30 epochs
echo "Starting Experiment 1: Segformer_efficientnet-b7_epoch30"
python train.py --model Segformer --encoder efficientnet-b7

# Experiment 2: DeepLabV3Plus with efficientnet-b7 encoder for 30 epochs
echo "Starting Experiment 2: DeepLabV3Plus_efficientnet-b7_epoch30"
python train.py --model DeepLabV3Plus --encoder efficientnet-b7

# Experiment 3: UPerNet with efficientnet-b4 encoder
# echo "Starting Experiment 3: UPerNet_efficientnet-b4_epoch30"
# python predict.py --experiment_name UPerNet_efficientnet-b4_epoch30_20250916_025717

# Experiment 4: Segformer with efficientnet-b4 encoder
# echo "Starting Experiment 4: Segformer_efficientnet-b4_epoch30"
# python predict.py --experiment_name Segformer_efficientnet-b4_epoch30_20250916_041357
