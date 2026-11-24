#!/bin/sh
# Measure every paper dataset's forest on the board (seed 1, fold 0; seed 0 lacks trees for PAMAP2, SAD, UMAFall).
# Int8 forest (findings 11.13), calibrated on the fold's training windows, so the datasets are needed.
# Writes mcu/results/nrf5340_forest.csv: the firmware's F, line plus the build's FLASH and RAM totals.
# (The uint8-leaves forest with float features is kept in nrf5340_forest_uint8_leaves.csv.)
#     DATASETS_DIR="/Volumes/Samsung SSD/nano-har/datasets" sh mcu/forest/run_all.sh [dataset ...]
set -e
cd "$(dirname "$0")/../.."
P=$PWD
. mcu/env.sh
OUT=mcu/results/nrf5340_forest.csv
LOG=mcu/build_forest/logs; mkdir -p $LOG
[ -f $OUT ] || echo "dataset,min_cycles,median_cycles,predicted,expected,feature_mismatches,nodes,leaves,model_bytes,ram_bytes,firmware_flash_bytes,firmware_ram_bytes" > $OUT
DS=${*:-"dsads hapt hhar mhealth motion_sense pamap2 sad uci_har uma_fall unimib_shar up_fall usc_had utd_mhad w_har wear wisdm"}
printf 'r\nh\nloadfile %s/mcu/build_forest/merged.hex\nr\ng\nq\n' "$P" > $LOG/flash.jlink
for d in $DS; do
  uv run python mcu/forest/gen_forest.py --datasets-dir "${DATASETS_DIR:?set DATASETS_DIR}" --run runs/random-forest_${d}_seed1_window3s --fold 0
  (cd $NCS && west build -b nrf5340dk/nrf5340/cpuapp -d $P/mcu/build_forest $P/mcu/forest) > $LOG/build_$d.txt 2>&1 \
    || { echo "$d: build failed ($(grep -o "overflowed by [0-9]* bytes" $LOG/build_$d.txt)), see $LOG/build_$d.txt"; continue; }
  # the linker prints B, KB or MB
  size() { awk -v r="$1" '$1 == r":" {m = $3 == "KB" ? 1024 : $3 == "MB" ? 1048576 : 1; print $2 * m; exit}' $LOG/build_$d.txt; }
  fl=$(size FLASH); ram=$(size RAM)
  # flashing a large image takes >10 s; a short capture ends before the result, which J-Link then hands to the next one
  sh mcu/capture.sh $LOG/serial_$d.txt 45 & sleep 1
  JLinkExe -device nRF5340_xxAA_APP -if SWD -speed 4000 -autoconnect 1 -SelectEmuBySN 1050064021 \
    -CommandFile $LOG/flash.jlink > $LOG/jlink_$d.txt 2>&1
  wait
  line=$(grep "^F,$d," $LOG/serial_$d.txt | tr -d '\r')
  [ -n "$line" ] || { echo "$d: no F line, see $LOG/serial_$d.txt"; continue; }
  echo "${line#F,},$fl,$ram" | tee -a $OUT
done
