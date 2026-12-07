"""HKU-mono: the `vicon_*` bags of HKU's monocular EVIO dataset, DAVIS346 camera.

GT is the Vicon pose recorded in the bag, used as published. Shared code:
`dapevo.datasets.hku`.

    python scripts/evaluate.py --sequence hku_mono:vicon_hdr1
"""

from dapevo.datasets.hku import specs
from dapevo.preprocess.hku_undistort import MONO

EVAL_SPEC, PREPROCESS_SPEC = specs(
    MONO,
    name="HKU-mono",
    preprocess_label="HKU-mono (DAVIS346)",
    sync_max_diff=0.03,  # 50 Hz Vicon GT (20 ms sampling)
)
