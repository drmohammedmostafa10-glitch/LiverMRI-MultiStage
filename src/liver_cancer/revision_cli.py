"""Command line for the Revision-1 protocol.

    python -m liver_cancer.revision_cli audit
    python -m liver_cancer.revision_cli splits
    python -m liver_cancer.revision_cli run --protocol grouped
    python -m liver_cancer.revision_cli run --protocol image_level
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from liver_cancer.cli import load_config
from liver_cancer.data import create_stratified_splits, seed_everything
from liver_cancer.models import BACKBONES
from liver_cancer.revision import (
    Protocol,
    audit_duplicates,
    create_grouped_split,
    environment_report,
    image_level_manifest,
    leakage_report,
    non_deep_baselines,
)


def _output(config: dict) -> Path:
    path = Path(config["output_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def command_audit(config: dict) -> None:
    output = _output(config)
    (output / "environment.json").write_text(json.dumps(environment_report(), indent=2), encoding="utf-8")
    audit = audit_duplicates(config["dataset_root"], output / "audit", config["near_duplicate_threshold"])
    print((output / "audit" / "duplicate_audit_summary.json").read_text(encoding="utf-8"))
    print(pd.read_csv(output / "audit" / "duplicate_audit_by_class.csv").to_string(index=False))
    print(f"{len(audit)} images audited")


def command_splits(config: dict) -> None:
    output = _output(config)
    audit = pd.read_csv(output / "audit" / "image_audit.csv")
    splits = output / "splits"
    splits.mkdir(exist_ok=True)
    original = create_stratified_splits(
        config["dataset_root"], splits / "image_level_raw.csv", seed=config["seed"],
        validation_fraction=config["validation_fraction"], test_fraction=config["test_fraction"],
    )
    image_level = image_level_manifest(original, audit)
    image_level.to_csv(splits / "image_level.csv", index=False)
    grouped = create_grouped_split(audit, config["seed"], config["validation_fraction"], config["test_fraction"])
    grouped.to_csv(splits / "grouped.csv", index=False)
    report = {"image_level": leakage_report(audit, image_level), "grouped": leakage_report(audit, grouped)}
    (splits / "leakage_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, frame in (("image_level", image_level), ("grouped", grouped)):
        print(name, len(frame))
        print(frame.groupby(["label", "split"]).size().unstack(fill_value=0).to_string())
    print(json.dumps(report, indent=2))


def command_run(config: dict, protocol: str, models: list[str] | None, seeds: list[int] | None, select_only: bool,
                controls: bool = False) -> None:
    output = _output(config)
    manifest = pd.read_csv(output / "splits" / f"{protocol}.csv")
    runner = Protocol(protocol, manifest, config, output)
    if select_only:
        print(json.dumps(runner.select_methods(), indent=2))
        return
    settings = config["protocols"][protocol]
    if controls:
        result = runner.run_controls(models or ["resnet18", "efficientnet_b0"], seeds or settings["seeds"])
        print(result[["stage", "model", "seed", "accuracy", "f1_macro", "auc_macro_ovr", "epochs_run"]].to_string(index=False))
        return
    result = runner.run_ablation(models or config["training"]["models"], seeds or settings["seeds"])
    print(result[["stage", "model", "seed", "accuracy", "f1_macro", "auc_macro_ovr", "epochs_run"]].to_string(index=False))


def command_baselines(config: dict) -> None:
    output = _output(config)
    frames = []
    for protocol in ("image_level", "grouped"):
        result = non_deep_baselines(pd.read_csv(output / "splits" / f"{protocol}.csv"), config["seed"])
        frames.append(result.assign(split=protocol))
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(output / "splits" / "non_deep_baselines.csv", index=False)
    print(table.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Revision-1 protocol: duplicate audit, grouped split, ablation")
    parser.add_argument("--config", default="configs/revision.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    commands.add_parser("splits")
    commands.add_parser("baselines", help="Learning-free / anatomy-free reference classifiers")
    run = commands.add_parser("run")
    run.add_argument("--protocol", choices=["image_level", "grouped"], required=True)
    run.add_argument("--models", nargs="+", choices=list(BACKBONES))
    run.add_argument("--seeds", nargs="+", type=int)
    run.add_argument("--select-only", action="store_true", help="Only run the validation benchmarks and method selection")
    run.add_argument("--controls", action="store_true", help="Run the shortcut controls (body only / corners only)")
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    seed_everything(config["seed"])
    if arguments.command == "audit":
        command_audit(config)
    elif arguments.command == "splits":
        command_splits(config)
    elif arguments.command == "baselines":
        command_baselines(config)
    else:
        command_run(config, arguments.protocol, arguments.models, arguments.seeds, arguments.select_only, arguments.controls)


if __name__ == "__main__":
    main()
