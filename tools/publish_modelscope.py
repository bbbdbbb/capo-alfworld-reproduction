#!/usr/bin/env python3
"""Stage reviewed ALFWorld results and publish them to a private ModelScope dataset repo."""

import argparse
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import re
import struct
import tempfile
import zlib


ENDPOINT = "https://modelscope.cn"
METHODS = ("capo", "ppo", "grpo")
SPLITS = {"seen": 140, "unseen": 134}
STATUSES = {"complete", "unverified", "pending", "missing_run"}
MAX_FILE_BYTES = 8 * 1024**2
MAX_LOG_BYTES = 128 * 1024**2
MAX_PAYLOAD_BYTES = 64 * 1024**2
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
SNAPSHOT_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
RUN_FILE = re.compile(r"methods/(capo|ppo|grpo)/run-[0-9]{2}/train\.log")
CONFIG_FILE = re.compile(r"methods/(capo|ppo|grpo)/(?:config-[0-9]{2}|run-[0-9]{2}/resolved-config)\.json")
FIGURES = ("training_curves.png", "evaluation_curves.png")
SCORE_FIELDS = (
    "method", "step", "split", "status", "successful_tasks", "evaluated_tasks", "expected_tasks", "success_percent",
)
METRIC_FIELDS = ("method", "step", "metric", "value")
METRIC_NAMES = re.compile(
    r"(?:actor/(?:pg_loss|grad_norm|capo/(?:valid_actions|action_clip_fraction|action_log_ratio_mean"
    r"|action_out_of_range_fraction|rollout_logprob_(?:action_sum_diff_abs_max|diff_abs_max|diff_abs_mean"
    r"|diff_mean|finite_actions|nonfinite_tokens|valid_tokens)))|critic/(?:vf_loss|grad_norm)"
    r"|train/(?:rewards|scores)/trajectory/mean|timing_s/(?:step|gen|reward|capo_compare_rollout_log_probs"
    r"|old_log_prob|ref|values|adv|update_critic|update_actor|testing|save_checkpoint|stop_profile|start_profile"
    r"|dump_rollout_generations)"
    r"|perf/max_memory_(?:allocated|reserved)_gb|response_length/(?:mean|max)"
    r"|val-(?:aux|core)/(?:alfworld_)?(?:valid_)?(?:seen|unseen)/success/mean@1)"
)
STEP_RE = re.compile(r"(?:^|\)\s+)step:\s*(\d+)\s* - ")
VALUE_RE = re.compile(r"(?:^| - )([\w@./-]+):\s*([^\s]+)(?=\s|$)")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NUMBER_RE = re.compile(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?")
SETTING_TYPES = {
    "algorithm.adv_estimator": {"gae", "grpo"},
    "algorithm.gamma": (int, float),
    "algorithm.lam": (int, float),
    "algorithm.norm_adv_by_std_in_grpo": bool,
    "data.seed": int,
    "data.train_batch_size": int,
    "data.val_batch_size": int,
    "data.max_prompt_length": int,
    "data.max_response_length": int,
    "trainer.n_gpus_per_node": int,
    "trainer.nnodes": int,
    "trainer.total_training_steps": int,
    "trainer.test_freq": int,
    "trainer.save_freq": int,
    "trainer.val_before_train": bool,
    "actor_rollout_ref.model.enable_activation_offload": bool,
    "actor_rollout_ref.actor.data_loader_seed": int,
    "actor_rollout_ref.actor.ppo_mini_batch_size": int,
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": int,
    "actor_rollout_ref.actor.optim.lr": (int, float),
    "actor_rollout_ref.actor.policy_loss.loss_mode": {"capo", "ppo", "grpo", "vanilla"},
    "actor_rollout_ref.actor.clip_ratio": (int, float),
    "actor_rollout_ref.actor.clip_ratio_low": (int, float),
    "actor_rollout_ref.actor.clip_ratio_high": (int, float),
    "actor_rollout_ref.actor.fsdp_config.param_offload": bool,
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload": bool,
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": int,
    "actor_rollout_ref.rollout.name": {"vllm"},
    "actor_rollout_ref.rollout.n": int,
    "actor_rollout_ref.rollout.temperature": (int, float),
    "actor_rollout_ref.rollout.gpu_memory_utilization": (int, float),
    "actor_rollout_ref.rollout.enforce_eager": bool,
    "actor_rollout_ref.rollout.enable_chunked_prefill": bool,
    "actor_rollout_ref.rollout.max_num_seqs": int,
    "actor_rollout_ref.rollout.max_num_batched_tokens": int,
    "actor_rollout_ref.rollout.tensor_model_parallel_size": int,
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": int,
    "actor_rollout_ref.rollout.engine_kwargs.vllm.seed": int,
    "actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len": int,
    "critic.data_loader_seed": int,
    "critic.ppo_mini_batch_size": int,
    "critic.ppo_micro_batch_size_per_gpu": int,
    "critic.forward_micro_batch_size_per_gpu": int,
    "critic.optim.lr": (int, float),
    "critic.model.fsdp_config.param_offload": bool,
    "critic.model.fsdp_config.optimizer_offload": bool,
}
CARD = """# ALFWorld single-seed reinforcement learning results

Evaluation scores and training metrics for CAPO, PPO, and GRPO are included where available.
The score status records whether a full-split evaluation was verified.
Completed metrics can be present while later training or evaluation remains pending.

The `results/` directory contains aggregate CSV tables and available plots. The
`methods/` directory contains selected resolved settings and numeric training log excerpts.
The manifest records SHA-256 digests of this staged snapshot.
"""


class PublishError(ValueError):
    """An expected failure with a message safe to show without SDK details."""


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def bounded_file(path):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"Expected a regular file up to 8 MiB: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"File grew beyond 8 MiB: {path.name}")
    return data


def numeric(text):
    if not NUMBER_RE.fullmatch(text):
        raise ValueError("Expected a numeric metric")
    result = float(text)
    if not math.isfinite(result):
        raise ValueError("Expected a finite metric")
    return result


def small_nonnegative_integer(text):
    if not re.fullmatch(r"[0-9]{1,6}", text):
        raise ValueError("Expected a nonnegative integer")
    return int(text)


def sanitize_csv(data, *, scores):
    fields = SCORE_FIELDS if scores else METRIC_FIELDS
    rows = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""))
    if not rows.fieldnames or not set(fields).issubset(rows.fieldnames):
        raise ValueError("Expected the report.py CSV schema")
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        method = row["method"].lower()
        if method not in METHODS:
            raise ValueError("Unknown training method")
        clean = {"method": method.upper(), "step": small_nonnegative_integer(row["step"])}
        if scores:
            split, status = row["split"], row["status"]
            if split not in SPLITS or status not in STATUSES:
                raise ValueError("Unknown split or evaluation status")
            clean.update(split=split, status=status)
            for field in ("successful_tasks", "evaluated_tasks", "expected_tasks"):
                clean[field] = small_nonnegative_integer(row[field]) if row[field] else ""
            percent = numeric(row["success_percent"]) if row["success_percent"] else ""
            if clean["expected_tasks"] != SPLITS[split] or (percent != "" and not 0 <= percent <= 100):
                raise ValueError("Unexpected ALFWorld split size or success percentage")
            if status == "complete" and (clean["evaluated_tasks"] != SPLITS[split]
                    or clean["successful_tasks"] == "" or percent == ""
                    or not math.isclose(percent, 100 * clean["successful_tasks"] / SPLITS[split], abs_tol=1e-6)):
                raise ValueError("A reported complete score is inconsistent with its counts")
            clean["success_percent"] = percent
        else:
            metric = row["metric"]
            if not METRIC_NAMES.fullmatch(metric):
                continue
            clean.update(metric=metric, value=numeric(row["value"]))
        writer.writerow(clean)
    return output.getvalue().encode()


def sanitize_png(data):
    signature = b"\x89PNG\r\n\x1a\n"
    if not data.startswith(signature):
        raise ValueError("Expected a PNG chart")
    retained = bytearray(signature)
    offset = len(signature)
    saw_data = False
    while offset + 12 <= len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        end = offset + 12 + length
        if end > len(data):
            raise ValueError("Truncated PNG chart")
        chunk = data[offset + 4:end - 4]
        name = chunk[:4]
        actual_crc = struct.unpack_from(">I", data, end - 4)[0]
        if zlib.crc32(chunk) != actual_crc or (offset == len(signature) and name != b"IHDR"):
            raise ValueError("Invalid PNG chart")
        if name in {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"}:
            retained.extend(data[offset:end])
        if name == b"IDAT":
            saw_data = True
        if name == b"IEND" and not length and saw_data and end == len(data):
            return bytes(retained)
        offset = end
    raise ValueError("Incomplete PNG chart")


def training_log(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("The run must contain its regular train.log")
    steps = {}
    with path.open("rb") as stream:
        remaining = min(path.stat().st_size, MAX_LOG_BYTES)
        while remaining:
            data = stream.readline(min(remaining, 1024**2))
            if not data:
                break
            remaining -= len(data)
            line = ANSI_RE.sub("", data.decode("utf-8", errors="replace")).strip()
            match = STEP_RE.search(line)
            if not match:
                continue
            metrics = {}
            for key, value in VALUE_RE.findall(line[match.end():]):
                if METRIC_NAMES.fullmatch(key) and NUMBER_RE.fullmatch(value):
                    metrics[key] = numeric(value)
            if metrics:
                steps.setdefault(small_nonnegative_integer(match[1]), {}).update(metrics)
    return format_log(steps)


def format_log(steps):
    return "".join(
        f"step:{number} - " + " - ".join(f"{name}:{value}" for name, value in sorted(metrics.items())) + "\n"
        for number, metrics in sorted(steps.items())
    ).encode()


def check_log(data):
    steps = {}
    for line in data.decode().splitlines():
        match = STEP_RE.match(line)
        if not match:
            raise ValueError("Unexpected text in staged training log")
        metrics = {}
        for field in line[match.end():].split(" - "):
            key, _, value = field.partition(":")
            if not METRIC_NAMES.fullmatch(key):
                raise ValueError("Unexpected metric in staged training log")
            metrics[key] = numeric(value)
        steps[small_nonnegative_integer(match[1])] = metrics
    if not steps or format_log(steps) != data:
        raise ValueError("Staged training log is empty or not canonical")


def allowed_setting(path, value):
    kind = SETTING_TYPES.get(path)
    if isinstance(kind, set):
        return isinstance(value, str) and value in kind
    types = kind if isinstance(kind, tuple) else (kind,)
    return type(value) in types and (type(value) is not float or math.isfinite(value))


def resolved_settings(path):
    try:
        import yaml
    except ImportError as error:
        raise ValueError("Install the ModelScope publishing requirements for YAML config selection") from error
    try:
        values = yaml.safe_load(bounded_file(path))
    except yaml.YAMLError:
        raise ValueError("Resolved configuration must be valid YAML or JSON") from None
    result = {}
    for setting in SETTING_TYPES:
        value = values
        for key in setting.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if allowed_setting(setting, value):
            result[setting] = value
    if not result:
        raise ValueError("No allowed resolved training settings were found")
    return json_bytes(result)


def dataset_card(files):
    scores = files.get("results/scores.csv")
    rows = list(csv.DictReader(StringIO(scores.decode()))) if scores is not None else []
    verified = {
        (row["method"].lower(), row["step"], row["split"])
        for row in rows if row["status"] == "complete"
    }
    expected = {(method, step, split) for method in METHODS for step in ("0", "100", "200") for split in SPLITS}
    status = "Complete benchmark snapshot" if expected <= verified else "Interim benchmark snapshot"
    lines = [CARD.rstrip(), "", f"**{status}.**"]
    if rows:
        lines.extend(("", "| Method | Step | Split | Status | Successful / evaluated | Success |",
                      "| --- | ---: | --- | --- | ---: | ---: |"))
        for row in rows:
            counts = f"{row['successful_tasks']} / {row['evaluated_tasks']}" if row["evaluated_tasks"] else "—"
            rate = f"{numeric(row['success_percent']):.2f}%" if row["success_percent"] else "—"
            lines.append(f"| {row['method']} | {row['step']} | {row['split']} | {row['status']} | {counts} | {rate} |")
    return ("\n".join(lines) + "\n").encode()


def create_payload(reports, runs, configs):
    files = {}
    if reports is not None:
        for name in ("scores.csv", "training_metrics.csv"):
            files[f"results/{name}"] = sanitize_csv(bounded_file(reports / name), scores=name == "scores.csv")
        for name in FIGURES:
            path = reports / name
            if path.exists() or path.is_symlink():
                files[f"results/{name}"] = sanitize_png(bounded_file(path))
    for method in METHODS:
        method_runs = [path for selected, path in runs if selected == method]
        method_configs = [path for selected, path in configs if selected == method]
        if len(method_runs) > 99 or len(method_configs) > 99:
            raise ValueError("At most 99 run segments and configurations per method")
        for number, path in enumerate(method_runs, 1):
            data = training_log(path / "train.log")
            if data:
                files[f"methods/{method}/run-{number:02d}/train.log"] = data
            resolved = path / "resolved.yaml"
            if resolved.exists() or resolved.is_symlink():
                files[f"methods/{method}/run-{number:02d}/resolved-config.json"] = resolved_settings(resolved)
        for number, path in enumerate(method_configs, 1):
            files[f"methods/{method}/config-{number:02d}.json"] = resolved_settings(path)
    if not files:
        raise ValueError("Provide reports, runs with numeric training logs, or resolved configurations")
    files["README.md"] = dataset_card(files)
    return files


def manifest(files):
    return json_bytes({"format": 1, "files": {
        name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in sorted(files.items())
    }})


def checked_payload(files):
    if "README.md" not in files or len(files) < 2:
        raise ValueError("Expected a generated results snapshot")
    if sum(map(len, files.values())) > MAX_PAYLOAD_BYTES:
        raise ValueError("Staged files exceed 64 MiB")
    for name, data in files.items():
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("A staged file exceeds 8 MiB")
        if name == "README.md":
            continue
        if name in {"results/scores.csv", "results/training_metrics.csv"}:
            if sanitize_csv(data, scores=name == "results/scores.csv") != data:
                raise ValueError("Unexpected content in staged results CSV")
        elif name in {f"results/{figure}" for figure in FIGURES}:
            if sanitize_png(data) != data:
                raise ValueError("Staged chart contains unexpected metadata")
        elif RUN_FILE.fullmatch(name):
            check_log(data)
        elif CONFIG_FILE.fullmatch(name):
            settings = json.loads(data)
            if (not isinstance(settings, dict) or not settings or json_bytes(settings) != data
                    or not all(allowed_setting(key, value) for key, value in settings.items())):
                raise ValueError("Unexpected content in staged resolved configuration")
        else:
            raise ValueError("Unexpected file in staged results")
    if files["README.md"] != dataset_card(files):
        raise ValueError("The dataset card does not match the staged results")


def write_stage(stage, files):
    for name, data in {**files, "manifest.json": manifest(files)}.items():
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def save_draft(stage, files):
    if stage.exists() or stage.is_symlink():
        raise ValueError("Choose a new directory for the local draft")
    stage.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".capo-stage-", dir=stage.parent) as directory:
        draft = Path(directory) / "draft"
        write_stage(draft, files)
        draft.rename(stage)


def read_stage(stage):
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError("Provide the staged directory created by prepare")
    expected = bounded_file(stage / "manifest.json")
    files = {}
    total = 0
    for path in stage.rglob("*"):
        if path.is_symlink():
            raise ValueError("Staged results must not contain symbolic links")
        if path.is_dir():
            continue
        name = path.relative_to(stage).as_posix()
        if name == "manifest.json":
            continue
        data = bounded_file(path)
        total += len(data)
        if total > MAX_PAYLOAD_BYTES:
            raise ValueError("Staged files exceed 64 MiB")
        files[name] = data
    checked_payload(files)
    if manifest(files) != expected:
        raise ValueError("Staged files do not match manifest.json; rerun prepare")
    return files


def private_repo(api, repo_id):
    repo = api.get_repo(repo_id, "dataset")
    visible = getattr(repo, "visibility", None)
    if visible not in (1, "private") or type(visible) is bool:
        raise PublishError("ModelScope did not confirm private dataset visibility")


def create_repo(api, repo_id):
    api.create_repo(repo_id, "dataset", visibility="private", description="ALFWorld reproduction results")
    private_repo(api, repo_id)


def upload_repo(api, repo_id, files, *, snapshot=None):
    if snapshot is not None and not SNAPSHOT_ID.fullmatch(snapshot):
        raise PublishError("Snapshot name must use lowercase letters, digits, dashes and underscores")
    private_repo(api, repo_id)
    with tempfile.TemporaryDirectory(prefix="capo-results-") as directory:
        stage = Path(directory)
        write_stage(stage, files)
        api.upload_folder(repo_id, "dataset", stage, path_in_repo=f"snapshots/{snapshot}" if snapshot else "",
                          commit_message="Publish ALFWorld experiment results", sync_remote_repo=False)


def method_path(value):
    method, separator, name = value.partition("=")
    if not separator or method.lower() not in METHODS or not name:
        raise argparse.ArgumentTypeError("Use CAPO=PATH, PPO=PATH, or GRPO=PATH")
    return method.lower(), Path(name).expanduser()


def repo_argument(value):
    if not REPO_ID.fullmatch(value):
        raise argparse.ArgumentTypeError("Use your ModelScope owner/repository name")
    return value


def snapshot_argument(value):
    if not SNAPSHOT_ID.fullmatch(value):
        raise argparse.ArgumentTypeError("Use 1–80 lowercase letters, digits, dashes and underscores")
    return value


def show(files):
    print(manifest(files).decode().rstrip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Generate a local allowlisted snapshot")
    prepare.add_argument("--reports", type=Path, help="Directory produced by report.py")
    prepare.add_argument("--run", action="append", default=[], type=method_path, metavar="METHOD=DIR")
    prepare.add_argument("--config", action="append", default=[], type=method_path, metavar="METHOD=FILE")
    prepare.add_argument("--stage", type=Path, required=True, help="New directory for the local draft")
    create = commands.add_parser("create", help="Explicitly create a private ModelScope dataset")
    upload = commands.add_parser("upload", help="Upload a verified snapshot to a private ModelScope dataset")
    upload.add_argument("--stage", type=Path, required=True)
    upload.add_argument("--snapshot", type=snapshot_argument, metavar="SLUG",
                        help="Keep this upload under snapshots/SLUG in the dataset")
    for command in (create, upload):
        command.add_argument("--repo", type=repo_argument, required=True, metavar="OWNER/NAME")
    for command in (prepare, create, upload):
        command.add_argument("--dry-run", action="store_true", help="Preview locally without writes or network calls")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            files = create_payload(args.reports, args.run, args.config)
            checked_payload(files)
            if not args.dry_run:
                save_draft(args.stage, files)
            show(files)
            return
        if args.action == "upload":
            files = read_stage(args.stage)
            if args.dry_run:
                if args.snapshot:
                    print(f"Dataset directory: snapshots/{args.snapshot}/")
                show(files)
                return
        if args.dry_run:
            print(f"Would create private ModelScope dataset {args.repo}")
            return
        from modelscope_hub import HubApi

        try:
            api = HubApi(endpoint=ENDPOINT)
            api.whoami()
            if args.action == "create":
                create_repo(api, args.repo)
            else:
                upload_repo(api, args.repo, files, snapshot=args.snapshot)
        except PublishError:
            raise
        except Exception as error:
            raise ValueError(f"ModelScope {args.action} failed ({type(error).__name__}). Check sign-in and write access.") from None
        print(f"Private ModelScope dataset: {ENDPOINT}/datasets/{args.repo}")
        if args.action == "upload" and args.snapshot:
            print(f"Dataset directory: snapshots/{args.snapshot}/")
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
