#!/usr/bin/env bash
set -euo pipefail

scripts="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
package="$(cd -- "$scripts/.." && pwd)"
config="$package/config"
root="${CAPO_ROOT:-$package}"
source_dir="$root/src/CAPO"
venv="$root/envs/train"
wheelhouse="${CAPO_WHEELHOUSE:-$root/cache/wheels}"
offline="${CAPO_OFFLINE:-0}"
phase="${1:-all}"
source_revision="175e6b6af4d452bc05d3ed548c3be36234711642"
model_revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
data_revision="5559836557a4d5ca8ce4cd2f747bdb1eb61c5"
source_patch="$package/patches/capo-v5-alfworld.patch"
checkpoint_patch="$package/patches/checkpoint-driver-state.patch"
torch_wheel="torch-2.8.0-cp310-cp310-manylinux_2_28_x86_64.whl"
vllm_wheel="vllm-0.11.0-cp38-abi3-manylinux1_x86_64.whl"
flash_wheel="flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"
textworld_wheel="textworld-1.7.0-py3-none-manylinux_2_5_x86_64.manylinux1_x86_64.manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
normalized_textworld="textworld-1.7.0-py3-none-manylinux_2_17_x86_64.whl"

usage() {
    printf '%s\n' 'Usage: bash scripts/prepare.sh [all|source|env|assets|preflight|wheelhouse]'
    printf '%s\n' 'Optional: CAPO_ROOT=/absolute/path CAPO_WHEELHOUSE=/absolute/path CAPO_OFFLINE=1'
    printf '%s\n' 'Offline source bootstrap accepts CAPO_SOURCE_BUNDLE=/absolute/path/to/upstream.bundle.'
}

fail() { printf 'prepare.sh: %s\n' "$*" >&2; exit 1; }

case "$phase" in
    all|source|env|assets|preflight|wheelhouse) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { usage >&2; exit 2; }
[[ "$root" == /* && "$wheelhouse" == /* ]] || fail 'Use absolute CAPO_ROOT and CAPO_WHEELHOUSE paths.'
[[ "$offline" == 0 || "$offline" == 1 ]] || fail 'CAPO_OFFLINE must be 0 or 1.'

matches_sha() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --check --strict --status
}

fetch() {
    local hash="$1" target="$2" url="$3"
    if [[ -f "$target" ]]; then
        matches_sha "$hash" "$target" || fail "SHA-256 mismatch: $target"
        return
    fi
    [[ "$offline" == 0 ]] || fail "Missing offline input: $target"
    mkdir -p -- "$(dirname -- "$target")"
    printf 'Downloading %s\n' "$target"
    curl --fail --show-error --location --retry 3 --connect-timeout 20 --speed-time 60 --speed-limit 1024 \
        --continue-at - --output "$target.part" "$url"
    matches_sha "$hash" "$target.part" || fail "SHA-256 mismatch: $target.part"
    mv -T -- "$target.part" "$target"
}

check_source() {
    [[ -d "$source_dir/.git" ]] || fail 'Run the source phase before preparing the training environment.'
    [[ "$(git -C "$source_dir" rev-parse HEAD)" == "$source_revision" ]] || fail "Expected upstream revision $source_revision in $source_dir."
    git -C "$source_dir" apply --reverse --check "$source_patch" || fail 'The pinned ALFWorld patch is missing or no longer applies in reverse.'
    git -C "$source_dir" apply --reverse --check "$checkpoint_patch" || fail 'Run the source phase to apply the checkpoint patch.'
}

prepare_source() {
    local upstream="${CAPO_SOURCE_BUNDLE:-https://github.com/AgentR1/CAPO.git}"
    [[ -f "$source_patch" ]] || fail "Missing patch: $source_patch"
    [[ -f "$checkpoint_patch" ]] || fail "Missing patch: $checkpoint_patch"
    if [[ ! -e "$source_dir" ]]; then
        if [[ "$offline" == 1 && ! -f "${CAPO_SOURCE_BUNDLE:-}" ]]; then
            fail 'Provide CAPO_SOURCE_BUNDLE or place the pinned upstream Git checkout at src/CAPO.'
        fi
        mkdir -p -- "$root/src"
        if [[ -n "${CAPO_SOURCE_BUNDLE:-}" ]]; then
            GIT_TERMINAL_PROMPT=0 git clone --no-checkout -- "$upstream" "$source_dir"
            git -C "$source_dir" checkout --detach "$source_revision"
        else
            git init --quiet "$source_dir"
        fi
    fi
    if [[ -d "$source_dir/.git" && "$offline" == 0 && -z "${CAPO_SOURCE_BUNDLE:-}" ]] \
            && ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
        GIT_TERMINAL_PROMPT=0 git -C "$source_dir" fetch --depth=1 --no-tags "$upstream" "$source_revision"
        git -C "$source_dir" checkout --detach "$source_revision"
    fi
    [[ -d "$source_dir/.git" && "$(git -C "$source_dir" rev-parse HEAD)" == "$source_revision" ]] \
        || fail "Expected a Git checkout at revision $source_revision in $source_dir."
    local patch
    for patch in "$source_patch" "$checkpoint_patch"; do
        if ! git -C "$source_dir" apply --reverse --check "$patch" 2>/dev/null; then
            git -C "$source_dir" apply --check "$patch"
            git -C "$source_dir" apply "$patch"
        fi
    done
    check_source
    printf 'Source ready at %s\n' "$source_dir"
}

prepare_assets() {
    local hash relative
    while read -r hash relative; do
        fetch "$hash" "$root/$relative" \
            "https://huggingface.co/Qwen/Qwen3-1.7B/resolve/$model_revision/${relative##*/}"
    done < "$config/SHA256SUMS.qwen1p7b"
    while read -r hash relative; do
        fetch "$hash" "$root/$relative" \
            "https://huggingface.co/datasets/Melmaphother/Agent-R1-data/resolve/$data_revision/${relative#data/}"
    done < "$config/SHA256SUMS.alfworld"
    "${CAPO_BOOTSTRAP_PYTHON:-python3}" "$scripts/extract_alfworld.py" "$root/data/alfworld/games.zip"
}

prepare_python() {
    [[ "$(uname -s)-$(uname -m)" == Linux-x86_64 ]] || fail 'The pinned CUDA wheels require Linux x86_64.'
    local bootstrap="${CAPO_TRAIN_PYTHON:-python3.10}"
    if [[ ! -x "$venv/bin/python" ]]; then
        command -v "$bootstrap" >/dev/null || fail 'Install Python 3.10 with venv support or set CAPO_TRAIN_PYTHON.'
        "$bootstrap" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
        mkdir -p -- "$root/envs"
        "$bootstrap" -m venv "$venv"
    fi
    "$venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
}

prepare_binary_wheels() {
    local hash filename url
    while read -r hash filename url; do
        [[ -n "$hash" && "$hash" != \#* ]] || continue
        fetch "$hash" "$wheelhouse/$filename" "$url"
    done < "$config/wheel-sources.tsv"
    # Always derive this wheel from the checked original. ZIP compression can vary across systems.
    "$venv/bin/python" "$scripts/normalize_textworld_wheel.py" "$wheelhouse/$textworld_wheel"
    sha256sum -- "$wheelhouse/$normalized_textworld"
}

prepare_environment() {
    check_source
    prepare_python
    prepare_binary_wheels
    local python="$venv/bin/python"
    local -a pip_indexes=(--find-links "$wheelhouse")
    if [[ "$offline" == 1 ]]; then
        pip_indexes+=(--no-index)
    else
        pip_indexes+=(--index-url "${CAPO_PYPI_INDEX:-https://pypi.org/simple}"
                      --extra-index-url https://download.pytorch.org/whl/cu128)
    fi
    if [[ -n "${CAPO_DRIVER_LIBRARY_DIR:-}" ]]; then
        [[ -d "$CAPO_DRIVER_LIBRARY_DIR" ]] || fail 'CAPO_DRIVER_LIBRARY_DIR does not exist.'
        export LD_LIBRARY_PATH="$CAPO_DRIVER_LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    # The planner may compile one wheel on an online wheelhouse build if none is published.
    export PATH="$venv/bin:$PATH"
    export PIP_CACHE_DIR="$root/cache/pip"
    local -a packages=(-c "$config/train-constraints.txt" -r "$config/train-requirements.txt"
        "$wheelhouse/$torch_wheel" "$wheelhouse/$vllm_wheel" "$wheelhouse/$normalized_textworld[pddl]")
    if [[ "$phase" == wheelhouse ]]; then
        [[ "$offline" == 0 ]] || fail 'Generate the wheelhouse on a networked Linux x86_64 machine first.'
        "$python" -m pip install "${pip_indexes[@]}" setuptools wheel 'cmake==3.31.6'
        "$python" -m pip wheel "${pip_indexes[@]}" --wheel-dir "$wheelhouse" \
            "${packages[@]}" "$source_dir/verl" setuptools wheel
        printf 'Wheelhouse ready at %s\n' "$wheelhouse"
        return
    fi
    if [[ "$offline" == 0 ]] && ! command -v cmake >/dev/null; then
        "$python" -m pip install "${pip_indexes[@]}" 'cmake==3.31.6'
    fi
    "$python" -m pip install "${pip_indexes[@]}" "${packages[@]}" --editable "$source_dir/verl"
    "$python" -c 'import torch; assert torch.version.cuda == "12.8" and torch.compiled_with_cxx11_abi(), torch.__version__'
    "$python" -m pip install --no-deps --no-index "$wheelhouse/$flash_wheel"
    "$python" -m pip check
    mkdir -p -- "$root/manifest"
    "$python" -m pip freeze > "$root/manifest/train-pip-freeze.txt"
}

preflight() {
    check_source
    [[ -x "$venv/bin/python" ]] || fail 'Run the env phase first.'
    if [[ -n "${CAPO_DRIVER_LIBRARY_DIR:-}" ]]; then
        [[ -d "$CAPO_DRIVER_LIBRARY_DIR" ]] || fail 'CAPO_DRIVER_LIBRARY_DIR does not exist.'
        export LD_LIBRARY_PATH="$CAPO_DRIVER_LIBRARY_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    (cd -- "$root" && sha256sum --check --strict "$config/SHA256SUMS.qwen1p7b" "$config/SHA256SUMS.alfworld")
    "$venv/bin/python" -m pip check
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$venv/bin/python" "$scripts/preflight.py" "$root"
}

case "$phase" in
    all) prepare_source; prepare_environment; prepare_assets; preflight ;;
    source) prepare_source ;;
    env|wheelhouse) prepare_environment ;;
    assets) prepare_assets ;;
    preflight) preflight ;;
esac
