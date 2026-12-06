#!/bin/bash

for s in COG0894 COG1150 UWD_097_T0; do
    uv run python -m experiments.frst.maps \
        --config experiments/frst/config.toml \
        --subject mIP_Data_swan_$s \
        --variants base "blur1.0-thorugh-slice1mm"
done 2>&1 | tee maps-winner.txt