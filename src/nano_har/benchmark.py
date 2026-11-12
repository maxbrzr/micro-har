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
    Dataset("w_har", "w-HAR", 750, 7, 9),
    Dataset("uca_ehar", "UCA-EHAR", 78, 7, 12),
    Dataset("uci_har", "UCI-HAR", 150, 9, 6),
    Dataset("daphnet", "Daphnet", 192, 9, 3),
    Dataset("motion_sense", "MotionSense", 150, 18, 6),
    Dataset("mhealth", "MHEALTH", 150, 23, 13),
    Dataset("hugadb", "HuGaDB", 180, 38, 12),
    Dataset("uma_fall", "UMAFall", 600, 39, 15),
    Dataset("up_fall", "UP-Fall", 60, 42, 11),
    Dataset("dsads", "DSADS", 75, 45, 19),
    Dataset("pamap2", "PAMAP2", 300, 52, 13),
]

MODELS = ["nano-har", "liteway-light"]
SEEDS = [0, 1, 2]
