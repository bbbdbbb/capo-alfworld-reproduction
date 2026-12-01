#!/usr/bin/env python3
"""Launch a single-seed ALFWorld experiment on one native 8×40 GiB GPU node."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from checkpoints import CHECKPOINT_SCHEMA, STATE_CONTENTS, explicit_checkpoint, latest_checkpoint


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
GPU_COUNT = 8
SEED = 41
TOTAL_STEPS = 200
GIB = 1024**3
CUDA_PREFLIGHT = """
import json
import torch

devices = []
for index in range(torch.cuda.device_count()):
    properties = torch.cuda.get_device_properties(index)
    free, total = torch.cuda.mem_get_info(index)
    devices.append({"cuda_index": index, "uuid": str(properties.uuid), "name": properties.name,
                    "free_bytes": free, "total_bytes": total,
                    "bf16_supported": properties.major >= 8})
print(json.dumps(devices))
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def json_write(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def hydra_value(value):
    if isinstance(value, dict):
        return "{" + ",".join(f"{key}:{json.dumps(item)}" for key, item in value.items()) + "}"
    return json.dumps(value, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("capo", "ppo", "grpo"))
    parser.add_argument("action", choices=("config", "smoke", "train", "eval"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="project root with src, envs, models, data")
    parser.add_argument("--run-name", help="unique directory name below ROOT/runs")
    parser.add_argument("--micro-batch", type=int, choices=(1, 2, 4),
                        help="per-GPU training micro-batch, inherited on resume or 1 on a fresh run")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume-from", type=Path, help="eight-rank global_step_N directory for train")
    resume.add_argument("--resume-latest", type=Path, metavar="RUN_DIR",
                        help="latest verified committed checkpoint from a production run")
    parser.add_argument("--checkpoint", type=Path, help="eight-rank global_step_200 directory for eval")
    args = parser.parse_args()
    if (args.resume_from is not None or args.resume_latest is not None) and args.action != "train":
        parser.error("--resume-from and --resume-latest are valid only with train")
    if (args.checkpoint is not None) != (args.action == "eval"):
        parser.error("eval requires --checkpoint; the flag is valid only with eval")
    if args.run_name is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.run_name = f"alfworld-Qwen3-1.7B-{args.method}-s{SEED}-{args.action}-{stamp}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        parser.error("--run-name must start with a letter or digit and contain only letters, digits, dots, _ or -")
    return args


def hydra_settings(args, root, source, run, checkpoint, restored_step):
    model = root / "models/Qwen3-1.7B"
    data = root / "data/alfworld"
    grouped = args.method == "grpo"
    capo = args.method == "capo"
    smoke = args.action == "smoke"
    evaluation = args.action == "eval"
    settings = {
        "data.train_files": str(data / "train.parquet"),
        "data.val_files": [str(data / "valid_seen.parquet"), str(data / "valid_unseen.parquet")],
        "data.train_batch_size": 16 if grouped else 128,
        "data.val_batch_size": 32,
        "data.train_max_samples": -1,
        "data.val_max_samples": 8 if smoke else -1,
        "data.max_prompt_length": 8192,
        "data.max_response_length": 4096,
        "data.filter_overlong_prompts": True,
        "data.truncation": "error",
        "data.return_raw_chat": True,
        "data.seed": SEED,
        "algorithm.adv_estimator": {"capo": "gae", "ppo": "token_gae", "grpo": "grpo"}[args.method],
        "algorithm.use_kl_in_reward": False,
        "actor_rollout_ref.model.path": str(model),
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.model.use_remove_padding": True,
        "actor_rollout_ref.actor.strategy": "fsdp",
        "actor_rollout_ref.actor.ppo_mini_batch_size": 128,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": args.micro_batch,
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.data_loader_seed": SEED,
        "actor_rollout_ref.actor.use_dynamic_bsz": False,
        "actor_rollout_ref.actor.ulysses_sequence_parallel_size": 1,
        "actor_rollout_ref.actor.policy_loss.loss_mode": "capo" if capo else "vanilla",
        "actor_rollout_ref.actor.clip_ratio_low": 0.001 if capo else 0.2,
        "actor_rollout_ref.actor.clip_ratio_high": 0.001 if capo else 0.2,
        "actor_rollout_ref.actor.use_kl_loss": True,
        "actor_rollout_ref.actor.kl_loss_coef": 0.001,
        "actor_rollout_ref.actor.kl_loss_type": "low_var_kl",
        "actor_rollout_ref.actor.entropy_coeff": 0,
        "actor_rollout_ref.actor.loss_agg_mode": "seq-mean-token-mean",
        "actor_rollout_ref.actor.optim.lr": 1e-6,
        "actor_rollout_ref.actor.optim.override_optimizer_config": {"foreach": False},
        "actor_rollout_ref.actor.checkpoint.save_contents": list(STATE_CONTENTS),
        "actor_rollout_ref.actor.checkpoint.load_contents": list(STATE_CONTENTS),
        "actor_rollout_ref.actor.checkpoint.async_save": False,
        "actor_rollout_ref.actor.fsdp_config.param_offload": True,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
        "actor_rollout_ref.ref.fsdp_config.param_offload": True,
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.n": 8 if grouped else 1,
        "actor_rollout_ref.rollout.temperature": 1.0,
        "actor_rollout_ref.rollout.top_p": 1.0,
        "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.calculate_log_probs": capo,
        "actor_rollout_ref.rollout.logprobs_mode": "processed_logprobs",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.25,
        "actor_rollout_ref.rollout.enforce_eager": False,
        "actor_rollout_ref.rollout.enable_chunked_prefill": True,
        "actor_rollout_ref.rollout.max_num_seqs": 16,
        "actor_rollout_ref.rollout.max_num_batched_tokens": 4096,
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.max_model_len": 12288,
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.seed": SEED,
        "actor_rollout_ref.rollout.agent.num_workers": 4,
        "actor_rollout_ref.rollout.agent.default_agent_flow": "alfworld_agent",
        "actor_rollout_ref.rollout.agent.agent_flow_config_path": str(source / "recipe/alfworld/base.yaml"),
        "actor_rollout_ref.rollout.trace.backend": None,
        "actor_rollout_ref.rollout.val_kwargs.temperature": 0,
        "actor_rollout_ref.rollout.val_kwargs.do_sample": False,
        "actor_rollout_ref.rollout.val_kwargs.n": 1,
        "reward_model.enable": False,
        "custom_reward_function.path": "recipe/alfworld/reward_fn.py",
        "custom_reward_function.name": "compute_score",
        "critic.enable": not grouped,
        "trainer.use_legacy_worker_impl": "enable",
        "trainer.n_gpus_per_node": GPU_COUNT,
        "trainer.nnodes": 1,
        "trainer.total_epochs": 10,
        "trainer.total_training_steps": 1 if smoke else TOTAL_STEPS,
        "trainer.critic_warmup": 0,
        "trainer.val_before_train": checkpoint is None or evaluation,
        "trainer.val_only": evaluation,
        "trainer.test_freq": 1 if smoke else 100,
        "trainer.save_freq": 1 if smoke else 25,
        "trainer.max_actor_ckpt_to_keep": 2,
        "trainer.max_critic_ckpt_to_keep": 2,
        "trainer.resume_mode": "resume_path" if checkpoint else "disable",
        "trainer.del_local_ckpt_after_load": False,
        "+trainer.save_driver_rng": True,
        "trainer.project_name": "ALFWorld_ARFT",
        "trainer.experiment_name": run.name,
        "trainer.logger": ["console", "tensorboard"],
        "trainer.default_local_dir": str(run / "checkpoints"),
        "trainer.rollout_data_dir": str(run / "rollout"),
        "trainer.validation_data_dir": str(run / "validation"),
        "hydra.run.dir": str(run / "hydra"),
        "hydra.job.chdir": False,
        "+ray_kwargs.ray_init.address": "local",
        "+ray_kwargs.ray_init.object_store_memory": 4 * GIB,
    }
    if grouped:
        settings["algorithm.norm_adv_by_std_in_grpo"] = True
    else:
        settings.update({
            "algorithm.gamma": 0.99,
            "algorithm.lam": 1.0,
            "critic.model.path": str(model),
            "critic.model.use_remove_padding": True,
            "critic.model.enable_gradient_checkpointing": True,
            "critic.model.fsdp_config.param_offload": True,
            "critic.model.fsdp_config.optimizer_offload": True,
            "critic.ppo_micro_batch_size_per_gpu": args.micro_batch,
            "critic.data_loader_seed": SEED,
            "critic.optim.lr": 1e-5,
            "critic.optim.override_optimizer_config": {"foreach": False},
            "critic.checkpoint.save_contents": list(STATE_CONTENTS),
            "critic.checkpoint.load_contents": list(STATE_CONTENTS),
        })
    if checkpoint:
        settings["trainer.resume_from_path"] = str(checkpoint)
    if not evaluation:
        settings["+trainer.initial_checkpoint_step"] = restored_step + 1
    return [f"{key}={hydra_value(value)}" for key, value in settings.items()]


def environment(root, source, run):
    env = dict(os.environ)
    env.update({
        "ALFWORLD_DATA_ROOT": str(root / "data/alfworld"),
        "CAPO_REPRO_SEED": str(SEED),
        "PYTHONHASHSEED": str(SEED),
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": str(root / "cache/huggingface"),
        "HF_HUB_OFFLINE": "1",
        "HYDRA_FULL_ERROR": "1",
        "VLLM_USE_V1": "1",
        "TENSORBOARD_DIR": str(run / "tensorboard"),
        "MALLOC_ARENA_MAX": "2",
        "MALLOC_TRIM_THRESHOLD_": "65536",
    })
    paths = [str(source), str(source / "verl")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def visible_gpus(python, source, env):
    queried = subprocess.run(
        [str(python), "-B", "-c", CUDA_PREFLIGHT], env=env, cwd=source, capture_output=True, text=True, check=True,
    )
    devices = json.loads(queried.stdout)
    if len(devices) != GPU_COUNT:
        raise ValueError(
            f"CUDA sees {len(devices)} devices. Request one node with eight GPUs and retain the scheduler's "
            "CUDA_VISIBLE_DEVICES assignment."
        )
    for gpu in devices:
        total = gpu["total_bytes"]
        free = gpu["free_bytes"]
        label = f"CUDA-visible device {gpu['cuda_index']} ({gpu['name']}, {gpu['uuid']})"
        if not 36 * GIB <= total <= 40 * GIB or not gpu["bf16_supported"]:
            raise ValueError(f"{label} reports {total / GIB:.2f} GiB. Use native 40 GiB-class GPUs with BF16 support.")
        if total - free > 2 * GIB:
            raise ValueError(f"{label} has only {free / GIB:.2f} GiB free. Wait for the assigned GPU to be idle.")
    if len({gpu["uuid"] for gpu in devices}) != GPU_COUNT:
        raise ValueError("CUDA did not report eight distinct device UUIDs. Check the scheduler allocation.")
    return devices


def gpu_uuid(value):
    return "GPU-" + value.strip().lower().removeprefix("gpu-")


def sample_gpus(assigned, env):
    result = subprocess.run(
        ["nvidia-smi", "-i", ",".join(assigned), "--query-gpu=uuid,memory.total,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=3, env=env,
    )
    samples = {}
    for uuid, total, used, utilization in csv.reader(result.stdout.splitlines()):
        uuid = gpu_uuid(uuid)
        if uuid not in assigned or uuid in samples:
            raise ValueError(f"unexpected or repeated device UUID {uuid}")
        total, used, utilization = int(total), int(used), int(utilization)
        if not 0 <= used <= total or not 0 <= utilization <= 100:
            raise ValueError(f"invalid memory or utilization for device {uuid}")
        samples[uuid] = (total, used, utilization)
    if samples.keys() != assigned.keys():
        raise ValueError(f"missing device UUIDs: {sorted(assigned.keys() - samples.keys())}")
    timestamp = utc_now()
    return [(timestamp, assigned[uuid], uuid, *metrics) for uuid, metrics in samples.items()]


def monitor_gpus(run, child, devices, env):
    assigned = {gpu_uuid(device["uuid"]): device["cuda_index"] for device in devices}
    last_warning = None
    with (run / "gpu-status.csv").open("w", encoding="utf-8", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp", "cuda_index", "gpu_uuid", "total_mib", "used_mib", "utilization_pct"))
        while child.poll() is None:
            try:
                writer.writerows(sample_gpus(assigned, env))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                warning = f"GPU telemetry did not yield a complete sample: {error}"
                if warning != last_warning:
                    print(f"{utc_now()} {warning}", file=sys.stderr, flush=True)
                last_warning = warning
            else:
                last_warning = None
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
    return child.returncode


def terminate_child(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def interrupt(signum, _frame):
    raise KeyboardInterrupt(signum)


def resolve_checkpoint(args):
    if args.resume_latest is not None:
        return latest_checkpoint(args.resume_latest, args.method, SEED, GPU_COUNT, TOTAL_STEPS)
    path = args.checkpoint or args.resume_from
    if path is not None:
        return explicit_checkpoint(path, args.method, SEED, GPU_COUNT, TOTAL_STEPS, eval_only=args.action == "eval")
    return None


def main():
    args = parse_args()
    root = args.root.resolve()
    source = root / "src/CAPO"
    run = root / "runs" / args.run_name
    python = root / "envs/train/bin/python"
    try:
        resumed = resolve_checkpoint(args)
        restored_step = resumed.step if resumed else 0
        checkpoint = resumed.checkpoint if resumed else None
        parent_metadata = (resumed.parent_metadata or {}) if resumed else {}
        inherited_micro_batch = parent_metadata.get("micro_batch")
        if args.micro_batch is None:
            args.micro_batch = inherited_micro_batch or 1
        elif inherited_micro_batch is not None and args.micro_batch != inherited_micro_batch:
            print(f"Checkpoint used micro-batch {inherited_micro_batch}; using explicit {args.micro_batch}.",
                  file=sys.stderr)
        if resumed:
            for note in resumed.notes:
                print(f"Resume: {note}", file=sys.stderr)
            print(f"Using checkpoint {checkpoint} at step {restored_step}.", flush=True)
        if not python.is_file():
            raise ValueError(f"Training Python is missing at {python}. Run the project environment setup first.")
        if not (source / "arft/main_agent_ppo.py").is_file():
            raise ValueError(f"CAPO source is missing at {source}. Run the project source setup first.")
        env = environment(root, source, run)
        command = [str(python), "-B", "-m", "arft.main_agent_ppo"]
        command += hydra_settings(args, root, source, run, checkpoint, restored_step)
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES="-1")
        resolved = subprocess.run(
            [*command, "--cfg", "job", "--resolve"], env=cpu_env, cwd=source, capture_output=True, text=True, check=True,
        )
        if resolved.stderr:
            print(resolved.stderr, end="", file=sys.stderr)
        if args.action == "config":
            print(resolved.stdout, end="")
            return 0

        if sys.platform != "linux":
            raise ValueError("GPU runs require Linux.")
        required = (
            root / "models/Qwen3-1.7B/config.json",
            root / "models/Qwen3-1.7B/model.safetensors.index.json",
            root / "data/alfworld/train.parquet",
            root / "data/alfworld/valid_seen.parquet",
            root / "data/alfworld/valid_unseen.parquet",
        )
        missing = next((path for path in required if not path.is_file()), None)
        if missing is not None:
            raise ValueError(f"Required input is missing at {missing}. Prepare the assets before launching.")
        devices = visible_gpus(python, source, env)
        run.mkdir(parents=True, exist_ok=False)
    except subprocess.CalledProcessError as error:
        print(f"CAPO preflight command failed (exit {error.returncode}).", file=sys.stderr)
        print(error.stderr or error.stdout or "", end="", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"CAPO preflight failed: {error}", file=sys.stderr)
        return 2

    started_at = utc_now()
    parent_run = (resumed.selected_from_run or resumed.parent_run) if resumed else None
    ancestry = parent_metadata.get("resume_ancestry", [])
    if not isinstance(ancestry, list):
        ancestry = []
    ancestry = [entry for entry in ancestry if isinstance(entry, str)]
    if parent_run is not None:
        ancestry.append(str(parent_run))
    (run / "resolved.yaml").write_text(resolved.stdout, encoding="utf-8")
    json_write(run / "run.json", {
        "method": args.method, "action": args.action, "seed": SEED,
        "world_size": GPU_COUNT, "checkpoint_schema": CHECKPOINT_SCHEMA,
        "started_at": started_at, "root": str(root), "source": str(source),
        "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"), "gpus": devices,
        "micro_batch": args.micro_batch, "checkpoint": str(checkpoint) if checkpoint else None,
        "restored_step": restored_step,
        "parent_run": str(parent_run) if parent_run else None,
        "checkpoint_run": str(resumed.parent_run) if resumed and resumed.parent_run else None,
        "resume_ancestry": ancestry, "command": command,
    })
    (run / "pid.txt").write_text(f"{os.getpid()}\n", encoding="utf-8")
    print(f"Run directory {run}. Log {run / 'train.log'}", flush=True)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        with (run / "train.log").open("w", encoding="utf-8") as stream:
            with subprocess.Popen(
                command, env=env, cwd=source, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            ) as child:
                try:
                    json_write(run / "status.json", {
                        "state": "running", "started_at": started_at, "pid": child.pid,
                    })
                    exit_code = monitor_gpus(run, child, devices, env)
                except BaseException:
                    terminate_child(child)
                    raise
    except KeyboardInterrupt as error:
        exit_code = 128 + int(error.args[0]) if error.args else 130
        json_write(run / "status.json", {"state": "interrupted", "exit_code": exit_code, "finished_at": utc_now()})
        return exit_code
    except OSError as error:
        print(f"Training launcher failed: {error}", file=sys.stderr)
        json_write(run / "status.json", {"state": "failed", "exit_code": 1, "finished_at": utc_now()})
        return 1
    exit_code = exit_code if exit_code >= 0 else 128 - exit_code
    json_write(run / "status.json", {
        "state": "completed" if exit_code == 0 else "failed", "exit_code": exit_code, "finished_at": utc_now(),
    })
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
