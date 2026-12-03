"""Upload flight logs to W&B, one run per flight. Flights that are already uploaded are skipped.

Settings are in `config/data/wandb.toml`. Log in once with `wandb login`.

Run as:

    $ python scripts/logging/upload_logs.py                      # all local logs not uploaded yet
    $ python scripts/logging/upload_logs.py --source real        # only real flights
    $ python scripts/logging/upload_logs.py <log.npz> <log.npz>  # only these files
    $ WANDB_MODE=offline python scripts/logging/upload_logs.py   # dry run, nothing is sent
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import fire
import numpy as np

from lsy_drone_racing.utils.wandb_logs import load_wandb_config, upload_flights

logger = logging.getLogger("lsy_drone_racing")


def main(*files: str, source: str | None = None):
    """Upload flight logs that are not in the W&B project yet.

    Args:
        files: The logs to upload. None uploads every log in the log directory of the config.
        source: Only upload flights of this source, "real" or "sim".
    """
    cfg = load_wandb_config()
    paths = [Path(f) for f in files] or sorted(cfg.log_dir.glob("*/*.npz"))
    if source is not None:
        paths = [p for p in paths if _source(p) == source]
    if not paths:
        logger.info(f"No flight logs to upload in {cfg.log_dir}")
        return
    uploaded, failed = upload_flights(paths, cfg)
    skipped = len(paths) - len(uploaded) - len(failed)
    logger.info(f"Uploaded {len(uploaded)}, already uploaded {skipped}, failed {len(failed)}")
    if failed:
        sys.exit(1)


def _source(path: Path) -> str:
    with np.load(path, allow_pickle=False) as f:
        return json.loads(str(f["meta"]))["source"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logger.setLevel(logging.INFO)
    fire.Fire(main)
