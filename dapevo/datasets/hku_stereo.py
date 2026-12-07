"""HKU-stereo: the `hku_*` bags of HKU's stereo EVIO dataset, left DAVIS346 only.

GT is the Vicon pose recorded in the bag, used as published. Frame intervals are
irregular, so `--fill_missing_rgb` rejects these sequences. Shared code:
`dapevo.datasets.hku`.

    python scripts/evaluate.py --sequence hku_stereo:hku_hdr_agg
"""

from dapevo.datasets.hku import specs
from dapevo.preprocess.hku_undistort import STEREO_LEFT

EVAL_SPEC, PREPROCESS_SPEC = specs(
    STEREO_LEFT, name="HKU-stereo", preprocess_label="HKU-stereo (DAVIS346, left)"
)
