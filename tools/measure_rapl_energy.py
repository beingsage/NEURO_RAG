#!/usr/bin/env python3
"""Measure whole-package RAPL energy around a command when counters are readable.

RAPL reports energy for a hardware power domain, not isolated process energy.
The artifact therefore records wall time and explicitly labels package energy
as whole-system/domain energy. It does not subtract idle power or attribute
joules to a process. If the kernel denies counter access, the command is not
started and a blocked artifact is still written.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


POWER_CAP_ROOT = Path("/sys/class/powercap")


def _read_counter(zone: Path) -> Tuple[int, int, str]:
    energy = int((zone / "energy_uj").read_text(encoding="ascii").strip())
    maximum_path = zone / "max_energy_range_uj"
    maximum = int(maximum_path.read_text(encoding="ascii").strip()) if maximum_path.exists() else 0
    name_path = zone / "name"
    name = name_path.read_text(encoding="ascii").strip() if name_path.exists() else zone.name
    return energy, maximum, name


def _discover_domains() -> Tuple[Dict[str, Path], List[Dict[str, str]]]:
    zones: Dict[str, Path] = {}
    errors: List[Dict[str, str]] = []
    seen_errors = set()
    if not POWER_CAP_ROOT.exists():
        return zones, [{"path": str(POWER_CAP_ROOT), "error": "powercap sysfs is unavailable"}]
    for entry in POWER_CAP_ROOT.iterdir():
        if not entry.name.startswith("intel-rapl") or not entry.is_dir():
            continue
        try:
            resolved_root = entry.resolve(strict=True)
        except OSError as exc:
            record = {"path": str(entry), "error": f"{type(exc).__name__}: {exc}"}
            if (record["path"], record["error"]) not in seen_errors:
                errors.append(record)
                seen_errors.add((record["path"], record["error"]))
            continue
        energy_files = ([resolved_root / "energy_uj"] if (resolved_root / "energy_uj").exists() else [])
        energy_files.extend(resolved_root.rglob("energy_uj"))
        for energy_file in energy_files:
            zone = energy_file.parent
            try:
                resolved = zone.resolve(strict=True)
                key = str(resolved)
                zones[key] = resolved
                _read_counter(resolved)
            except (OSError, ValueError) as exc:
                record = {"path": str(zone), "error": f"{type(exc).__name__}: {exc}"}
                if (record["path"], record["error"]) not in seen_errors:
                    errors.append(record)
                    seen_errors.add((record["path"], record["error"]))
    return zones, errors


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _counter_snapshot(zones: Mapping[str, Path]) -> Dict[str, Tuple[int, int, str]]:
    return {key: _read_counter(zone) for key, zone in zones.items()}


def measure(command: Sequence[str], output_path: Path, interval_seconds: float = 0.1) -> Dict[str, Any]:
    if not command:
        raise ValueError("A command is required after --")
    if interval_seconds <= 0.0:
        raise ValueError("Sampling interval must be positive")

    zones, access_errors = _discover_domains()
    readable_zones: Dict[str, Path] = {}
    for key, zone in zones.items():
        try:
            _read_counter(zone)
            readable_zones[key] = zone
        except (OSError, ValueError) as exc:
            access_errors.append({"path": str(zone), "error": f"{type(exc).__name__}: {exc}"})

    base: Dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"platform": platform.platform(), "python": platform.python_version()},
        "measurement": {
            "provider": "Linux powercap RAPL sysfs",
            "scope": "whole hardware domain; includes unrelated processes and background activity",
            "process_energy_attribution": False,
            "idle_baseline_subtracted": False,
            "sampling_interval_seconds": float(interval_seconds),
        },
        "command": list(command),
        "counter_access_errors": access_errors,
    }
    if not readable_zones:
        base.update({
            "status": "blocked",
            "reason": "No readable RAPL energy counters; command was not started.",
            "exit_code": None,
            "wall_seconds": None,
            "domains": {},
        })
        _atomic_json(output_path, base)
        print(json.dumps({"status": "blocked", "output": str(output_path.resolve()),
                          "reason": base["reason"]}))
        return base

    start_snapshot = _counter_snapshot(readable_zones)
    started = time.perf_counter()
    try:
        process = subprocess.Popen(command)
    except OSError as exc:
        base.update({
            "status": "command_start_error",
            "reason": f"{type(exc).__name__}: {exc}",
            "exit_code": None,
            "wall_seconds": 0.0,
            "domains": {},
        })
        _atomic_json(output_path, base)
        raise

    previous = start_snapshot
    accumulated_uj = {key: 0 for key in readable_zones}
    while process.poll() is None:
        time.sleep(interval_seconds)
        current = _counter_snapshot(readable_zones)
        for key, (energy_uj, maximum_uj, _) in current.items():
            previous_energy = previous[key][0]
            delta = energy_uj - previous_energy
            if delta < 0 and maximum_uj > 0:
                delta += maximum_uj
            if delta >= 0:
                accumulated_uj[key] += delta
        previous = current

    end_snapshot = _counter_snapshot(readable_zones)
    for key, (energy_uj, maximum_uj, _) in end_snapshot.items():
        previous_energy = previous[key][0]
        delta = energy_uj - previous_energy
        if delta < 0 and maximum_uj > 0:
            delta += maximum_uj
        if delta >= 0:
            accumulated_uj[key] += delta
    wall_seconds = time.perf_counter() - started
    domains: Dict[str, Any] = {}
    for key, (start_uj, _, name) in start_snapshot.items():
        domains[f"{name}@{key}"] = {
            "name": name,
            "sysfs_path": key,
            "start_energy_uj": int(start_uj),
            "end_energy_uj": int(end_snapshot[key][0]),
            "max_energy_range_uj": int(end_snapshot[key][1]),
            "energy_delta_joules": float(accumulated_uj[key] / 1_000_000.0),
            "power_watts_mean": float(accumulated_uj[key] / 1_000_000.0 / wall_seconds)
            if wall_seconds > 0.0 else None,
        }
    base.update({
        "status": "completed" if process.returncode == 0 else "command_failed",
        "exit_code": int(process.returncode),
        "wall_seconds": float(wall_seconds),
        "domains": domains,
    })
    _atomic_json(output_path, base)
    print(json.dumps({"status": base["status"], "exit_code": base["exit_code"],
                      "wall_seconds": base["wall_seconds"], "domains": domains,
                      "output": str(output_path.resolve())}))
    return base


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="JSON artifact path")
    parser.add_argument("--interval", type=float, default=0.1, help="RAPL polling interval in seconds")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="Workload command; separate it from options with --")
    args = parser.parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    try:
        result = measure(command, args.output, args.interval)
    except ValueError as exc:
        parser.error(str(exc))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
