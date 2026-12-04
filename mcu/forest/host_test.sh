#!/bin/sh
# Bit-exactness of the int8 forest firmware code (src/forest_int8.h) against micro_har's predict_int8, on the host,
# for every paper dataset (seed 1, fold 0, the forests on the board): all test windows of the fold, up to 5000.
#     DATASETS_DIR="/Volumes/Samsung SSD/nano-har/datasets" sh mcu/forest/host_test.sh [dataset ...]
set -e
cd "$(dirname "$0")/../.."
H=mcu/build_forest_host
DS=${*:-"dsads hapt hhar mhealth motion_sense pamap2 sad uci_har uma_fall unimib_shar up_fall usc_had utd_mhad w_har wear wisdm"}
for d in $DS; do
  uv run python mcu/forest/gen_forest.py --datasets-dir "$DATASETS_DIR" --run runs/random-forest_${d}_seed1_window3s \
    --fold 0 --host-test 5000 2>&1 | grep -v "whar-datasets\|Auditing" > /dev/null
  cc -O2 -std=c11 -Wall -Wextra -Wno-unused-function -o $H/host_test mcu/forest/src/host_test.c -lm
  $H/host_test $H "$(cat $H/count.txt)" || echo "$d: MISMATCH"
done
