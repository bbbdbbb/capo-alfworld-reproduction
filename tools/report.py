#!/usr/bin/env python3
"""Report ALFWorld evaluation and learning curves from one or more training runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path


METHODS = {
    "CAPO": ("#235ab0", "-", "o"),
    "PPO": ("#a65018", "--", "s"),
    "GRPO": ("#21805d", ":", "^"),
}
EXPECTED = {"seen": 140, "unseen": 134}
TRAINING_PANELS = {
    "train/rewards/trajectory/mean": "Mean trajectory reward",
    "critic/vf_loss": "Critic value loss",
    "timing_s/step": "Training step duration (seconds)",
}
STEP_PATTERN = re.compile(r"\bstep:\s*(\d+)\s*(?:-|$)")
METRIC_PATTERN = re.compile(
    r"([\w@./-]+):\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
    r"(?=\s|$)"
)
SUCCESS_TAG = re.compile(r"val-(?:aux|core)/([^/]+)/success/mean@1$")


def split_name(value):
    value = str(value).lower().removeprefix("alfworld_").removeprefix("valid_")
    return value if value in EXPECTED else None


def tracked(tag):
    return (
        tag in TRAINING_PANELS
        or tag == "train/scores/trajectory/mean"
        or tag.startswith(("timing_s/", "actor/capo/"))
        or SUCCESS_TAG.fullmatch(tag) is not None
    )


def run_argument(argument):
    method, separator, run = argument.partition("=")
    method = method.upper()
    if not separator or method not in METHODS or not run:
        raise argparse.ArgumentTypeError("Use METHOD=RUN_DIRECTORY (CAPO, PPO, or GRPO)")
    path = Path(run).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Run directory does not exist: {path}")
    return method, path


def read_scalars(run):
    scalars = {}
    log = run / "train.log"
    if not log.is_file():
        log = run / "launcher.log"
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                step = STEP_PATTERN.search(line)
                if step is None:
                    continue
                for tag, number in METRIC_PATTERN.findall(line[step.end():]):
                    value = float(number)
                    if tracked(tag) and math.isfinite(value):
                        scalars[tag, int(step[1])] = (value, str(log))

    event_dirs = sorted({file.parent for file in (run / "tensorboard").rglob("events.out.tfevents.*")})
    if not event_dirs:
        return scalars
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print(f"TensorBoard unavailable. Using console scalars for {run}.", file=sys.stderr)
        return scalars

    latest = {}
    for path in event_dirs:
        try:
            events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
            for tag in filter(tracked, events.Tags()["scalars"]):
                for event in events.Scalars(tag):
                    key = tag, event.step
                    if not math.isfinite(event.value):
                        continue
                    if key not in latest or event.wall_time >= latest[key]:
                        latest[key] = event.wall_time
                        scalars[key] = event.value, str(path)
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Could not read TensorBoard data in {path}: {error}", file=sys.stderr)
    return scalars


def read_validation(run, step):
    directory = run / "validation"
    dump = directory / f"{step}.jsonl"
    partial = not dump.is_file()
    if partial:
        dump = directory / f"{step}.partial.jsonl"
    if not dump.is_file():
        return {}

    progress_file = directory / f"{step}.progress.json"
    invalid = False
    expected_dump_count = None
    if progress_file.is_file():
        try:
            progress = json.loads(progress_file.read_text(encoding="utf-8"))
            completed = int(progress["completed_trajectories"])
            total = int(progress["total_trajectories"])
            invalid = int(progress["global_step"]) != step or not 0 <= completed <= total
            partial |= progress["status"] != "completed" or completed != total
            if not partial:
                expected_dump_count = total
        except (KeyError, TypeError, ValueError):
            invalid = True

    episodes = {split: {} for split in EXPECTED}
    with dump.open(encoding="utf-8") as stream:
        for order, line in enumerate(stream):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                split = split_name(row.get("split"))
                task = row.get("task_id")
                episode = row.get("trajectory_uids") or task
                if split is None or not episode or int(row.get("step", step)) != step:
                    raise ValueError("Unknown split, trajectory identifier, or evaluation step")
                position = int(row.get("num_steps", 0)), int(row.get("step_indices", -1)), order
                previous = episodes[split].get(str(episode))
                outcome = row.get("success")
                success = int(outcome) if type(outcome) in (bool, int, float) and outcome in (0, 1) else None
                if previous is None or position >= previous[0]:
                    episodes[split][str(episode)] = position, success, str(task) if task else None
            except json.JSONDecodeError:
                if not partial or line.endswith("\n"):
                    invalid = True
            except (AttributeError, TypeError, ValueError):
                invalid = True

    if expected_dump_count is not None:
        invalid |= sum(map(len, episodes.values())) != expected_dump_count

    result = {}
    for split, expected in EXPECTED.items():
        values = list(episodes[split].values())
        count = len(values)
        task_ids = [task for _, _, task in values if task]
        duplicate_tasks = len(set(task_ids)) < len(task_ids)
        unknown_outcome = any(success is None for _, success, _ in values)
        if invalid or duplicate_tasks or unknown_outcome or count > expected:
            status = "invalid"
        elif partial:
            status = "partial"
        elif count == expected:
            status = "complete"
        elif count:
            status = "subset"
        else:
            status = "missing_split"
        wins = sum(success for _, success, _ in values) if count and status != "invalid" else None
        result[split] = dict(
            status=status,
            successful_tasks=wins,
            evaluated_tasks=count,
            success_percent=100 * wins / count if wins is not None else None,
            source=str(dump),
        )
    return result


def collect(inputs, steps):
    training, scores = [], []
    for method, paths in inputs.items():
        scalars, evaluations = {}, {}
        for run in paths:
            current = read_scalars(run)
            scalars.update(current)
            for step in steps:
                validation = read_validation(run, step)
                if validation:
                    evaluations[step] = validation
                    continue
                fallback = {}
                for (tag, number), (value, source) in current.items():
                    match = SUCCESS_TAG.fullmatch(tag)
                    split = split_name(match[1]) if match else None
                    if number == step and split and 0 <= value <= 1:
                        fallback[split] = dict(
                            status="unverified",
                            success_percent=value * 100,
                            source=source,
                        )
                if fallback:
                    evaluations[step] = fallback

        for tag, step in sorted(scalars, key=lambda key: (key[1], key[0])):
            if SUCCESS_TAG.fullmatch(tag) is None:
                value, source = scalars[tag, step]
                training.append(dict(method=method, step=step, metric=tag, value=value, source=source))
        for step in steps:
            for split, expected in EXPECTED.items():
                scores.append(dict(
                    method=method, step=step, split=split, expected_tasks=expected,
                    **evaluations.get(step, {}).get(split, {"status": "pending" if paths else "missing_run"}),
                ))
    return training, scores


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def score_cell(row):
    status = row["status"]
    score = row.get("success_percent")
    if score is None:
        return status.replace("_", " ")
    denominator = row.get("evaluated_tasks")
    counts = f" ({row['successful_tasks']}/{denominator})" if denominator else ""
    suffix = f" [{status}]" if status != "complete" else ""
    return f"{score:.2f}%{counts}{suffix}"


def write_score_table(path, scores):
    lines = [
        "# ALFWorld evaluation", "",
        "Full-split win rates use 140 Seen and 134 Unseen tasks. Subset, partial, and unverified "
        "rates are labeled and excluded from the evaluation curves.",
        "", "| Method | Step | Seen | Unseen |",
        "|---|---:|---:|---:|",
    ]
    for index in range(0, len(scores), 2):
        seen, unseen = scores[index:index + 2]
        cells = (seen["method"], str(seen["step"]), score_cell(seen), score_cell(unseen))
        lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_reports(directory, training, scores, steps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    def style_axis(axis, ylabel):
        axis.set(xlabel="Training step", ylabel=ylabel)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.22)
        if axis.lines:
            axis.legend(frameon=False)
        else:
            axis.text(0.5, 0.5, "No verified observations", ha="center", va="center", transform=axis.transAxes)

    def save(figure, name):
        for extension in ("png", "pdf"):
            figure.savefig(directory / f"{name}.{extension}", dpi=180)
        plt.close(figure)

    figure, axes = plt.subplots(1, len(TRAINING_PANELS), figsize=(13.2, 4.2), layout="constrained")
    figure.suptitle("ALFWorld training dynamics", fontweight="bold")
    for axis, (tag, label) in zip(axes, TRAINING_PANELS.items(), strict=True):
        for method, (color, linestyle, marker) in METHODS.items():
            values = {row["step"]: row["value"] for row in training if row["method"] == method and row["metric"] == tag}
            if values:
                x = range(min(values), max(values) + 1)
                axis.plot(
                    x, [values.get(step, math.nan) for step in x], label=method,
                    color=color, linestyle=linestyle, marker=marker if len(values) <= 12 else None,
                    linewidth=1.6, markersize=4,
                )
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        style_axis(axis, label)
    save(figure, "training_curves")

    figure, axes = plt.subplots(1, len(EXPECTED), figsize=(9.4, 4.2), layout="constrained")
    figure.suptitle("ALFWorld full-split evaluation", fontweight="bold")
    for axis, (split, expected) in zip(axes, EXPECTED.items(), strict=True):
        for method, (color, linestyle, marker) in METHODS.items():
            values = {
                row["step"]: row["success_percent"] for row in scores
                if row["method"] == method and row["split"] == split and row["status"] == "complete"
            }
            if values:
                axis.plot(
                    steps, [values.get(step, math.nan) for step in steps], label=method,
                    color=color, linestyle=linestyle, marker=marker, linewidth=1.6, markersize=5,
                )
        axis.set_title(f"{split.capitalize()} ({expected} tasks)")
        axis.set_xticks(steps)
        axis.set_ylim(0, 100)
        style_axis(axis, "Task success (%)")
    save(figure, "evaluation_curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", action="append", type=run_argument, required=True, metavar="METHOD=PATH",
        help="Training run directory. Repeat a method for chronologically ordered resume segments.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 100, 200], help="Evaluation steps to report.")
    parser.add_argument("--no-plots", action="store_true", help="Export CSV and Markdown without matplotlib.")
    args = parser.parse_args()
    steps = sorted(set(args.steps))
    if steps[0] < 0:
        parser.error("--steps must be nonnegative")
    inputs = {method: [] for method in METHODS}
    assigned = set()
    for method, path in args.run:
        if path in assigned:
            parser.error(f"Run directory supplied more than once: {path}")
        assigned.add(path)
        inputs[method].append(path)

    directory = args.output_dir.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    training, scores = collect(inputs, steps)
    write_csv(directory / "training_metrics.csv", training, ["method", "step", "metric", "value", "source"])
    write_csv(
        directory / "scores.csv", scores,
        ["method", "step", "split", "status", "successful_tasks", "evaluated_tasks", "expected_tasks", "success_percent", "source"],
    )
    write_score_table(directory / "scores.md", scores)
    if not args.no_plots:
        try:
            plot_reports(directory, training, scores, steps)
        except ImportError as error:
            parser.error(f"Figures require matplotlib. Tables are available in {directory}. {error}")
    complete = sum(row["status"] == "complete" for row in scores)
    print(f"Wrote reports to {directory}; verified full evaluation splits: {complete}/{len(scores)}")


if __name__ == "__main__":
    main()
