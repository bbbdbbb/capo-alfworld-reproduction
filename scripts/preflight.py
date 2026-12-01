"""Verify the pinned CAPO environment, ALFWorld splits and local Qwen model."""

from importlib.metadata import version
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import pyarrow.parquet as pq
from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoTokenizer
import verl


VERSIONS = {
    "torch": "2.8.0",
    "torchvision": "0.23.0+cu128",
    "torchaudio": "2.8.0+cu128",
    "vllm": "0.11.0",
    "flash-attn": "2.8.3",
    "transformers": "4.57.6",
    "ray": "2.55.1",
    "alfworld": "0.4.2",
    "textworld": "1.7.0",
    "numpy": "1.26.4",
}
SPLITS = {"train": 3_553, "valid_seen": 140, "valid_unseen": 134}


def verify_environment(source: Path) -> None:
    assert sys.version_info[:2] == (3, 10), sys.version
    for package, expected in VERSIONS.items():
        installed = version(package)
        assert installed == expected, (package, installed, expected)
    assert torch.version.cuda == "12.8" and torch.compiled_with_cxx11_abi(), torch.__version__
    assert Path(verl.__file__).resolve().is_relative_to(source / "verl" / "verl"), verl.__file__

    if os.environ.get("CAPO_PREFLIGHT_CPU_ONLY") == "1":
        print("Checked installed versions and CUDA ABI (GPU checks skipped).")
        return

    import flash_attn_2_cuda
    import vllm._C

    print("Native extensions:", flash_attn_2_cuda.__file__, vllm._C.__file__)
    subprocess.run([
        "nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv",
    ], check=True, timeout=8)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA/BF16 unavailable"
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        assert properties.major >= 8, (index, properties.name, properties.major)
        print(f"CUDA device {index}: {properties.name}, {properties.total_memory / 1024**3:.2f} GiB")


def verify_model(model: Path) -> None:
    config = AutoConfig.from_pretrained(model, local_files_only=True)
    assert (config.model_type, config.num_hidden_layers, config.hidden_size) == ("qwen3", 28, 2048)
    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    assert len(index) == 311 and len(set(index.values())) == 2
    for shard in sorted(set(index.values())):
        with safe_open(model / shard, framework="pt", device="cpu") as archive:
            assert set(archive.keys()) == {name for name, file in index.items() if file == shard}, shard
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    messages = [{"role": "user", "content": "Choose the next ALFWorld action."}]
    options = dict(tokenize=False, add_generation_prompt=True)
    default = tokenizer.apply_chat_template(messages, **options)
    assert default == tokenizer.apply_chat_template(messages, enable_thinking=True, **options)
    assert default != tokenizer.apply_chat_template(messages, enable_thinking=False, **options)
    print(f"Verified Qwen3-1.7B, {len(index)} tensor keys and native thinking template.")


def verify_alfworld(data: Path) -> None:
    from recipe.alfworld.env.alfworld_wrapper import AlfworldTextworldEnv

    env = AlfworldTextworldEnv(str(data), max_episode_steps=20)
    for split, expected in SPLITS.items():
        rows = pq.read_table(data / f"{split}.parquet", columns=["extra_info"]).to_pylist()
        assert len(rows) == expected, (split, len(rows), expected)
        game_paths = [row["extra_info"]["game_relative_path"] for row in rows]
        for target in game_paths:
            path = PurePosixPath(target)
            assert not path.is_absolute() and ".." not in path.parts and "\\" not in target, target
            assert (data / "games" / target).is_file(), target
        observation, info = env.reset_with_info(game_paths[0])
        assert observation and info["admissible_commands"], split
        result = env.step(info["admissible_commands"][0])
        assert len(result) == 4 and isinstance(result[2], bool), split
        print(f"ALFWorld {split}: {len(rows)} game paths and real reset/step verified.")


def main(root: Path) -> None:
    source = root / "src" / "CAPO"
    sys.path.insert(0, str(source))
    verify_environment(source)
    verify_model(root / "models" / "Qwen3-1.7B")
    verify_alfworld(root / "data" / "alfworld")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
