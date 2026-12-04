"""The 16 datasets of the NanoHAR paper, from the HARena suite, ordered by number of sensor channels."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Dataset:
    id: str          # whar-datasets id
    name: str        # display name, as in the paper
    T: int           # time steps per 3 s window
    C: int           # sensor channels
    K: int           # classes as the model sees them (whar-datasets num_of_activities)


DATASETS = [
    Dataset("wisdm", "WISDM", 60, 3, 6),
    Dataset("unimib_shar", "UniMiB-SHAR", 150, 3, 17),
    Dataset("hapt", "HAPT", 150, 6, 12),
    Dataset("utd_mhad", "UTD-MHAD", 150, 6, 27),
    Dataset("usc_had", "USC-HAD", 300, 6, 12),
    Dataset("hhar", "HHAR", 150, 6, 6),
    Dataset("w_har", "w-HAR", 750, 7, 9),
    Dataset("uci_har", "UCI-HAR", 150, 9, 6),
    Dataset("wear", "WEAR", 150, 12, 18),
    Dataset("motion_sense", "MotionSense", 150, 18, 6),
    Dataset("mhealth", "MHEALTH", 150, 23, 13),
    Dataset("uma_fall", "UMAFall", 600, 39, 15),
    Dataset("up_fall", "UP-Fall", 60, 42, 11),
    Dataset("dsads", "DSADS", 75, 45, 19),
    Dataset("pamap2", "PAMAP2", 300, 52, 13),
    Dataset("sad", "SAD", 150, 60, 7),
]

# Extension (2026-11-18): further HARena datasets with at most ~50k windows at 3 s (GOTOV and Hang-Time left out),
# plus HARMES from whar-datasets. On 2026-11-19 WEAR, SAD and HHAR moved into the paper set in place of UCA-EHAR,
# HuGaDB and Daphnet, which stay here so their runs remain usable. K is whar-datasets' num_of_activities, T is 3 s at
# the native rate (HHAR resampled to 50 Hz).
EXTRA_DATASETS = [
    Dataset("harmes", "HARMES", 150, 12, 15),
    Dataset("opportunity", "Opportunity", 90, 133, 5),
    Dataset("real_disp", "REALDISP", 150, 117, 34),
    Dataset("har70", "HAR70+", 150, 6, 7),
    Dataset("uca_ehar", "UCA-EHAR", 78, 7, 12),
    Dataset("daphnet", "Daphnet", 192, 9, 3),
    Dataset("hugadb", "HuGaDB", 180, 38, 12),
]

MODELS = ["nano-har", "liteway-light"]
SEEDS = [0, 1, 2]
