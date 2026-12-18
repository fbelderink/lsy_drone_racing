"""Upload flight logs to W&B and download them again.

Every flight becomes one W&B run with the flight id as run id, so the runs table of the project is
the index of all flights:

- config: the flight's metadata (source, drone, controller, git commit, race and controller config)
- summary: its outcome (end reason, gates passed, duration) and a few statistics
- tags: source, drone, config and end reason, for quick filters
- history: speed, height, compute time and, for MPPI logs, ESS and the disturbance estimate; for
  L1 logs also the L1 compensation and estimates
- files: the `.npz` log itself, as `<flight_id>.npz`

As the run id is the flight id, a flight is uploaded at most once: uploading again skips it.

Artifacts are kept for what is versioned and consumed: datasets built from a selection of flights,
and models trained on them. A single flight is a run, not an artifact.

`wandb` is imported only inside the functions, so the rest of the package works without it.
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lsy_drone_racing.utils.flight_log import load_flight
from lsy_drone_racing.utils.l1_analysis import summarize

if TYPE_CHECKING:
    from lsy_drone_racing.utils.flight_log import LoadedFlight

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parents[2]
CONFIG_FILE = ROOT / "config" / "data" / "wandb.toml"
JOB_TYPE = "flight"  # W&B job type of the flight runs, to tell them apart from training runs
LEGACY_ARTIFACT_TYPE = "flight"  # first uploads stored the log as an artifact of this type


@dataclass
class WandbConfig:
    """Where the flight logs are stored, see `config/data/wandb.toml`."""

    entity: str
    project: str
    log_dir: Path  # absolute local directory of the flight logs

    @property
    def path(self) -> str:
        """The project path `<entity>/<project>` of the W&B API."""
        return f"{self.entity}/{self.project}"


def load_wandb_config(file: Path = CONFIG_FILE) -> WandbConfig:
    """Read the W&B settings, failing early if they are not filled in."""
    with open(file, "rb") as f:
        cfg = tomllib.load(f)
    missing = [k for k in ("entity", "project") if not cfg.get(k)]
    if missing:
        raise ValueError(f"Set {', '.join(missing)} in {file}")
    log_dir = Path(cfg.get("log_dir", "logs/flights"))
    _load_api_key(Path(cfg.get("api_key_file", "secrets/wandb_api_key")))
    return WandbConfig(
        cfg["entity"], cfg["project"], log_dir if log_dir.is_absolute() else ROOT / log_dir
    )


def _load_api_key(file: Path):
    """Use the API key in `file` unless WANDB_API_KEY is set, for machines shared by several users.

    Without the file and the variable, wandb falls back to the key of `wandb login` in ~/.netrc.
    """
    file = file if file.is_absolute() else ROOT / file
    if os.environ.get("WANDB_API_KEY") or not file.exists():
        return
    if file.stat().st_mode & 0o077:
        logger.warning(f"{file} is readable by other users, restrict it with: chmod 600 {file}")
    key = file.read_text().strip()
    if key:
        os.environ["WANDB_API_KEY"] = key


def uploaded_flights(cfg: WandbConfig) -> dict[str, bool]:
    """Every flight run in the W&B project and whether its log is stored with it.

    A run without its log remains when the log was deleted, or when an upload was interrupted after
    the run was created. Empty in offline mode (WANDB_MODE=offline).

    Returns:
        Flight id -> whether the run has its log.
    """
    import wandb

    if os.environ.get("WANDB_MODE") in ("offline", "dryrun", "disabled"):
        return {}

    runs = wandb.Api().runs(cfg.path, filters={"jobType": JOB_TYPE}, per_page=1000)
    return {run.id: _has_log(run) for run in runs}


def _has_log(run: Any) -> bool:
    """Whether a flight run stores its log, as file or, for early uploads, as artifact."""
    name = f"{run.id}.npz"
    if any(f.name == name for f in run.files()):
        return True
    return any(a.type == LEGACY_ARTIFACT_TYPE for a in run.logged_artifacts())


def upload_flight(file: Path, cfg: WandbConfig) -> str:
    """Upload one flight log as a W&B run with the log as file of the run.

    Args:
        file: The `.npz` flight log.
        cfg: W&B settings.

    Returns:
        The URL of the run.
    """
    import wandb

    flight = load_flight(file)
    meta = flight.meta
    flight_id = meta["flight_id"]
    outcome_keys = ("n_steps", "duration", "gates_passed", "finished", "end_reason")
    config = {k: v for k, v in meta.items() if k not in outcome_keys}

    run = wandb.init(
        entity=cfg.entity,
        project=cfg.project,
        id=flight_id,
        name=flight_id,
        job_type=JOB_TYPE,
        group=meta["start_time"][:10],  # one group per day, e.g. a lab session
        config=config,
        tags=flight_tags(meta),
        resume="never",  # an existing run with this id is an error, never overwritten
        settings=wandb.Settings(silent=True),
    )
    try:
        _log_history(run, flight)
        run.summary.update({k: meta[k] for k in outcome_keys} | _summary_stats(flight))
        # Stored as <flight_id>.npz in the run's files, whatever the local file is called
        if file.name != f"{flight_id}.npz":
            raise ValueError(f"{file.name} does not match the flight id {flight_id}")
        run.save(str(file), base_path=str(file.parent), policy="now", glob=False)
        url = run.url
    except BaseException:
        run.finish(exit_code=1)
        raise
    run.finish()
    return url


def attach_log(file: Path, cfg: WandbConfig) -> str:
    """Store a flight log with its existing run that lacks it, keeping its config and history.

    Returns:
        The URL of the run.
    """
    import wandb

    run = wandb.init(
        entity=cfg.entity,
        project=cfg.project,
        id=file.stem,
        resume="must",  # never creates a new run
        settings=wandb.Settings(silent=True),
    )
    try:
        run.save(str(file), base_path=str(file.parent), policy="now", glob=False)
        url = run.url
    except BaseException:
        run.finish(exit_code=1)
        raise
    run.finish()
    return url


def upload_flights(files: list[Path], cfg: WandbConfig) -> tuple[list[Path], list[Path]]:
    """Upload every flight log that is not in the project yet.

    Flights without a run are uploaded as new runs. Flights whose run exists without its log get the
    log attached to that run. A failed upload is logged and skipped, so one bad file does not stop
    the others. Files that failed are uploaded by the next call.

    Returns:
        The uploaded and the failed files. Files already in the project are in neither.
    """
    known = uploaded_flights(cfg)
    uploaded, failed = [], []
    for file in files:
        flight_id = file.stem
        if known.get(flight_id):
            logger.debug(f"{flight_id} already uploaded")
            continue
        try:
            if flight_id in known:
                url = attach_log(file, cfg)
                logger.info(f"Attached the log to the existing run {flight_id}: {url}")
            else:
                url = upload_flight(file, cfg)
                logger.info(f"Uploaded {flight_id}: {url}")
            uploaded.append(file)
        except Exception as e:
            logger.warning(f"Uploading {file} failed: {type(e).__name__}: {e}")
            failed.append(file)
    return uploaded, failed


def fetch_flights(
    cfg: WandbConfig, filters: dict[str, Any] | None = None, overwrite: bool = False
) -> list[Path]:
    """Download the flight logs of the project that match the filters into `cfg.log_dir`.

    Args:
        cfg: W&B settings.
        filters: W&B run filters (MongoDB syntax), combined with the job type of flights, e.g.
            {"config.source": "real", "summary_metrics.finished": True}.
        overwrite: Download logs that already exist locally again.

    Returns:
        The local paths of all matching logs, downloaded or already present.
    """
    import wandb

    runs = wandb.Api().runs(cfg.path, filters={"jobType": JOB_TYPE, **(filters or {})})
    paths = []
    for run in runs:
        target = cfg.log_dir / str(run.config.get("start_time", "unknown"))[:10]
        path = target / f"{run.id}.npz"
        if path.exists() and not overwrite:
            paths.append(path)
            continue
        if not _download_log(run, path):
            logger.warning(f"{run.id} has no flight log")
            continue
        logger.info(f"Downloaded {path}")
        paths.append(path)
    return paths


def _download_log(run: Any, path: Path) -> bool:
    """Download a flight run's log to `path`, from its files or, for early uploads, its artifact."""
    if any(f.name == path.name for f in run.files()):
        run.file(path.name).download(root=str(path.parent), replace=True)
        return True
    artifacts = [a for a in run.logged_artifacts() if a.type == LEGACY_ARTIFACT_TYPE]
    if artifacts:
        artifacts[-1].download(root=str(path.parent))
        return True
    return False


def flight_tags(meta: dict) -> list[str]:
    """Tags of a flight's run: source, drone, config, battery capacity and why it ended."""
    tags = [meta["source"], meta["drone_name"], Path(meta["config"]).stem]
    if meta.get("battery_mah") is not None:
        tags.append(f"{meta['battery_mah']}mAh")
    reason = meta.get("end_reason", "").split(":")[0]  # "error: <message>" -> "error"
    if reason:
        tags.append(reason)
    if meta.get("git_dirty"):
        tags.append("dirty")
    return list(dict.fromkeys(t[:64] for t in tags if t))  # unique, W&B allows 64 characters


def _summary_stats(flight: LoadedFlight) -> dict[str, float]:
    s = flight.steps
    speed = np.linalg.norm(s["vel"], axis=-1)
    stats = {
        "max_speed": float(speed.max()),
        "mean_speed": float(speed.mean()),
        "max_height": float(s["pos"][:, 2].max()),
        "median_compute_ms": float(np.median(s["compute_ms"])),
        "max_compute_ms": float(s["compute_ms"].max()),
    }
    if "ess" in s:
        stats["min_ess"] = float(s["ess"].min())
    # L1 and lab checks (thrust offset vs. IMU, motor saturation, delay), the numbers only
    checks = summarize(flight)
    stats |= {
        k: v
        for k, v in checks.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in L1_SKIPPED
    }
    return stats


# Entries of `l1_analysis.summarize` that are already in the run's config or summary
L1_SKIPPED = ("gates_passed", "duration_s", "compute_ms_median", "battery_mah")
# History series of L1 logs: name -> (field, column)
L1_HISTORY = {
    "l1_thrust": ("u_l1", 3),
    "l1_thrust_desired": ("u_l1_desired", 3),
    "sigma_thrust": ("sigma_m", 0),
    "sigma_roll": ("sigma_m", 1),
    "sigma_pitch": ("sigma_m", 2),
    "sigma_yaw": ("sigma_m", 3),
    "sigma_side_x": ("sigma_um", 0),
    "sigma_side_y": ("sigma_um", 1),
}


def _log_history(run: Any, flight: LoadedFlight):
    """Log a few time series per step, with the flight time as x-axis."""
    s = flight.steps
    t = s["t"] - s["t"][0]
    run.define_metric("flight_time")
    run.define_metric("*", step_metric="flight_time")
    speed = np.linalg.norm(s["vel"], axis=-1)
    for k in range(len(t)):
        row = {
            "flight_time": float(t[k]),
            "speed": float(speed[k]),
            "height": float(s["pos"][k, 2]),
            "compute_ms": float(s["compute_ms"][k]),
            "gates_passed": int(s["n_gates_passed"][k]),
        }
        if "ess" in s:
            row["ess"] = float(s["ess"][k])
        if "dist" in s:
            row["dist_z"] = float(s["dist"][k, 2])
        if "progress" in s:
            row["progress"] = float(s["progress"][k])
        for name, (key, column) in L1_HISTORY.items():
            if key in s:
                row[name] = float(s[key][k, column])
        run.log(row, step=k)
