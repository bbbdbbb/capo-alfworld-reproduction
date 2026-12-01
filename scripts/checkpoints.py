"""Find and inspect saved training checkpoints without importing PyTorch."""

from dataclasses import dataclass
import json
from pathlib import Path
from pickletools import genops
import re
from zipfile import BadZipFile, ZipFile


STEP_DIR = re.compile(r"global_step_([1-9][0-9]*)")
TRACKER = "latest_checkpointed_iteration.txt"
STATE_CONTENTS = ("model", "optimizer", "extra")
CHECKPOINT_SCHEMA = 2
MAX_PICKLE_METADATA = 16 * 1024**2


@dataclass(frozen=True)
class ResumeState:
    checkpoint: Path
    step: int
    parent_run: Path | None
    parent_metadata: dict | None
    selected_from_run: Path | None = None
    notes: tuple[str, ...] = ()


def read_run_metadata(run, method, seed, world_size, required):
    manifest = run / "run.json"
    if not manifest.is_file():
        if required:
            raise ValueError(f"Run metadata missing at {manifest}. Use an explicit checkpoint path after verification.")
        return None
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid run metadata at {manifest}")
    count = metadata.get("world_size")
    if count is None and isinstance(metadata.get("gpus"), list):
        count = len(metadata["gpus"])
    if (metadata.get("method"), metadata.get("seed"), count) != (method, seed, world_size):
        raise ValueError(f"{manifest} does not match method={method}, seed={seed}, world size={world_size}")
    if metadata.get("action") != "train":
        raise ValueError(f"{manifest} belongs to {metadata.get('action')!r}. Restore a production train checkpoint.")
    if metadata.get("micro_batch") not in (1, 2, 4):
        raise ValueError(f"{manifest} does not record a supported training micro-batch")
    if metadata.get("checkpoint_schema", 1) not in (1, CHECKPOINT_SCHEMA):
        raise ValueError(f"{manifest} uses an unsupported checkpoint schema")
    return metadata


def inspect_archive(path, required_fields):
    try:
        with ZipFile(path) as archive:
            names = archive.namelist()
            metadata = [item for item in archive.infolist() if item.filename.endswith("/data.pkl")]
            if len(metadata) != 1 or not 0 < metadata[0].file_size <= MAX_PICKLE_METADATA:
                raise ValueError("missing or invalid PyTorch data.pkl record")
            prefix = metadata[0].filename.removesuffix("data.pkl")
            if f"{prefix}version" not in names or not any(name.startswith(f"{prefix}data/") for name in names):
                raise ValueError("missing PyTorch version or tensor storage records")
            fields = required_fields.intersection(
                value for _, value, _ in genops(archive.read(metadata[0])) if isinstance(value, str)
            )
            if fields != required_fields:
                raise ValueError(f"missing state metadata {', '.join(sorted(required_fields - fields))}")
    except (OSError, BadZipFile, RuntimeError, ValueError) as error:
        raise ValueError(f"Invalid checkpoint archive {path}: {error}") from None


def inspect_checkpoint(checkpoint, method, world_size, driver_state_required=False):
    match = STEP_DIR.fullmatch(checkpoint.name)
    if not match:
        raise ValueError(f"Expected a global_step_N directory, got {checkpoint}")
    roles = ("actor",) if method == "grpo" else ("actor", "critic")
    if method == "grpo" and (checkpoint / "critic").exists():
        raise ValueError(f"GRPO expects an actor-only checkpoint: {checkpoint}")
    required = {
        "model": {"model.embed_tokens.weight"},
        "optim": {"state", "param_groups", "step", "exp_avg", "exp_avg_sq"},
        "extra_state": {"lr_scheduler", "base_lrs", "last_epoch", "rng", "cpu", "cuda", "numpy", "random"},
    }
    inspect_archive(checkpoint / "data.pt", {"_sampler_iter_state"})
    driver_state = checkpoint / "driver_state.pt"
    if driver_state_required or driver_state.exists():
        inspect_archive(driver_state, {"version", "global_step", "rng", "cpu", "numpy", "random"})
    for role in roles:
        shard_dir = checkpoint / role
        expected = {
            f"{component}_world_size_{world_size}_rank_{rank}.pt"
            for component in required
            for rank in range(world_size)
        }
        actual = {path.name for path in shard_dir.glob("*_world_size_*_rank_*.pt")}
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"{shard_dir} does not contain exactly the {world_size}-rank state shards. "
                f"Missing: {missing}. Unexpected: {extra}."
            )
        for component, fields in required.items():
            for rank in range(world_size):
                inspect_archive(shard_dir / f"{component}_world_size_{world_size}_rank_{rank}.pt", fields)
    return int(match[1])


def verify_step(step, total_steps, eval_only):
    if eval_only and step != total_steps:
        raise ValueError(f"Evaluation expects global_step_{total_steps}, got global_step_{step}")
    if not eval_only and step >= total_steps:
        raise ValueError(f"Training already reached step {total_steps}. Use eval with that checkpoint.")


def explicit_checkpoint(checkpoint, method, seed, world_size, total_steps, eval_only):
    checkpoint = checkpoint.resolve()
    parent = checkpoint.parent.parent if checkpoint.parent.name == "checkpoints" else checkpoint.parent
    metadata = read_run_metadata(parent, method, seed, world_size, required=False)
    require_driver = metadata is not None and metadata.get("checkpoint_schema") == CHECKPOINT_SCHEMA
    step = inspect_checkpoint(checkpoint, method, world_size, driver_state_required=require_driver)
    verify_step(step, total_steps, eval_only)
    notes = ()
    if metadata is None:
        notes = (f"No run.json next to {checkpoint}; checkpoint structure was validated, but method and seed "
                 "cannot be verified from provenance. Use only a trusted checkpoint.",)
    return ResumeState(checkpoint, step, parent if metadata is not None else None, metadata, notes=notes)


def latest_checkpoint(run, method, seed, world_size, total_steps):
    run = run.resolve()
    metadata = read_run_metadata(run, method, seed, world_size, required=True)
    directory = run / "checkpoints"
    tracker = directory / TRACKER
    notes = []
    try:
        value = tracker.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[1-9][0-9]*", value) or int(value) > total_steps:
            raise ValueError(f"Invalid checkpoint tracker {tracker}")
        committed = int(value)
    except (OSError, ValueError) as error:
        notes.append(str(error))
        committed = None

    candidates = []
    if committed is not None:
        for path in directory.glob("global_step_*"):
            match = STEP_DIR.fullmatch(path.name)
            if match and int(match[1]) <= committed and path.is_dir():
                candidates.append((int(match[1]), path))
        if not any(step == committed for step, _ in candidates):
            notes.append(f"Tracker points to missing global_step_{committed}")
    for step, path in sorted(candidates, reverse=True):
        try:
            inspect_checkpoint(
                path, method, world_size, driver_state_required=metadata.get("checkpoint_schema") == CHECKPOINT_SCHEMA,
            )
        except ValueError as error:
            notes.append(str(error))
            continue
        verify_step(step, total_steps, eval_only=False)
        return ResumeState(path, step, run, metadata, run, tuple(notes))

    prior_path = metadata.get("checkpoint")
    prior_step = metadata.get("restored_step")
    if isinstance(prior_path, str) and type(prior_step) is int and prior_step > 0:
        try:
            prior = explicit_checkpoint(Path(prior_path), method, seed, world_size, total_steps, eval_only=False)
            if prior.step != prior_step:
                raise ValueError(f"Recorded parent checkpoint step {prior_step} did not match {prior.step}")
        except ValueError as error:
            notes.append(str(error))
        else:
            notes.extend(prior.notes)
            notes.append(f"No valid local commit in {run}; resuming from its recorded input {prior.checkpoint}")
            return ResumeState(prior.checkpoint, prior.step, prior.parent_run, metadata, run, tuple(notes))

    reason = "; ".join(notes) or "no committed checkpoint directories"
    raise ValueError(f"No valid committed checkpoint in {run}: {reason}")
