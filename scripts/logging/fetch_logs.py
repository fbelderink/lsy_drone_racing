"""Download flight logs from W&B into the local log directory. Local logs are not downloaded again.

Settings are in `config/data/wandb.toml`. Log in once with `wandb login`.

Run as:

    $ python scripts/logging/fetch_logs.py                          # every flight
    $ python scripts/logging/fetch_logs.py --source real --drone cf3
    $ python scripts/logging/fetch_logs.py --since 2026-12-01 --finished False
    $ python scripts/logging/fetch_logs.py --tag crashed --tag cf3   # flights with all these tags
"""

from __future__ import annotations

import logging

import fire

from lsy_drone_racing.utils.wandb_logs import fetch_flights, load_wandb_config

logger = logging.getLogger("lsy_drone_racing")


def main(
    source: str | None = None,
    drone: str | None = None,
    config: str | None = None,
    since: str | None = None,
    finished: bool | None = None,
    tag: str | list[str] | None = None,
    overwrite: bool = False,
):
    """Download the flight logs that match all given filters.

    Args:
        source: "real" or "sim".
        drone: Drone name, e.g. cf3.
        config: Race config file name, e.g. real_track.toml.
        since: Earliest start date, YYYY-MM-DD.
        finished: Only finished (True) or unfinished (False) flights.
        tag: Tag or list of tags the flights must all have.
        overwrite: Download logs that already exist locally again.
    """
    filters = {}
    if source is not None:
        filters["config.source"] = source
    if drone is not None:
        filters["config.drone_name"] = drone
    if config is not None:
        filters["config.config"] = config
    if since is not None:
        filters["config.start_time"] = {"$gte": since}
    if finished is not None:
        filters["summary_metrics.finished"] = finished
    if tag is not None:
        filters["tags"] = {"$all": [tag] if isinstance(tag, str) else list(tag)}

    cfg = load_wandb_config()
    paths = fetch_flights(cfg, filters, overwrite=overwrite)
    logger.info(f"{len(paths)} matching flight logs in {cfg.log_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logger.setLevel(logging.INFO)
    fire.Fire(main)
