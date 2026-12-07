"""Evaluate DAPEVO on full TartanEvent sequences and report ATE, AUC and FPS.

    python scripts/evaluate_tartanevent.py

The default split is the validation set, the sequences held out from training (DPVO's
`test_split`). The competition set is evaluated by
`scripts/evaluate.py --dataset tartan_competition`.
"""

from __future__ import annotations

import os

from dapevo.evaluation.tartanevent import main

if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
