"""Reference models NanoHAR is compared against."""
from .cnn_har import CNNHAR
from .liteway import LITEWAYClassifier
from .liteway_light import LITEWAYLightClassifier
from .mlp_har import MLPHARClassifier
from .random_forest import RandomForestHAR
from .tiny_har import TinyHARClassifier
from .tinierhar import TinierHARClassifier

__all__ = ["CNNHAR", "LITEWAYClassifier", "LITEWAYLightClassifier", "MLPHARClassifier", "RandomForestHAR",
           "TinierHARClassifier", "TinyHARClassifier"]
