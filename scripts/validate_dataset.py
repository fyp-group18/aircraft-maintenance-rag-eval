#!/usr/bin/env python3
"""Validate dataset integrity for HITL-DSS evaluation benchmark.

Checks:
- Case counts match expected values
- No duplicate IDs
- Required fields present in every case
- Fault codes in datasets match the inventory
- Difficulty/type/manual distributions reported
"""

import json
import sys
from collections import Counter
from pathlib import Path


def validate() -> bool:
    datasets_dir = Path(__file__).parent.parent / "datasets"
    errors: list[str] = []
    warnings: list[str] = []

    # Load inventory
    inventory_path = datasets_dir / "fault_code_inventory.json"
    if not inventory_path.exists():
        errors.append(f"Inventory file not found: {inventory_path}")
        print(f"FATAL: {errors[-1]}")
        return False

    with open(inventory_path) as f:
        inventory = json.load(f)
    valid_codes = {item["fault_code"] for item in inventory}
    print(f"Inventory: {len(valid_codes)} fault codes")

    # Validate each dataset
    for name, filename, expected_count in [
        ("Table", "eval_dataset.json", 150),
        ("Prose", "prose_mini_eval.json", 150),
        ("Image", "image_eval_dataset.json", 45),
    ]:
        path = datasets_dir / filename
        if not path.exists():
            errors.append(f"{name}: file not found at {path}")
            continue

        with open(path) as f:
            data = json.load(f)

        # Count check
        if len(data) != expected_count:
            errors.append(
                f"{name}: expected {expected_count} cases, got {len(data)}"
            )

        # Unique IDs
        ids = [d["id"] for d in data]
        if len(ids) != len(set(ids)):
            dupes = [id_ for id_, c in Counter(ids).items() if c > 1]
            errors.append(f"{name}: duplicate IDs: {dupes}")

        # Required fields
        required = [
            "id",
            "observation",
            "manual_source",
            "rationale",
            "difficulty_tier",
            "observation_type",
        ]
        for case in data:
            missing = [f for f in required if f not in case]
            if missing:
                errors.append(
                    f"{name} {case.get('id', '?')}: missing fields {missing}"
                )

        # Fault code validation against inventory
        for case in data:
            fc = case.get("ground_truth_fault_code")
            if fc and fc != "NONE" and fc not in valid_codes:
                errors.append(
                    f"{name} {case['id']}: fault code '{fc}' not in inventory"
                )

            # Check ambiguous_alternatives
            for alt in case.get("ambiguous_alternatives", []):
                if alt not in valid_codes:
                    warnings.append(
                        f"{name} {case['id']}: alternative '{alt}' not in inventory"
                    )

        # Distribution
        tiers = Counter(d.get("difficulty_tier") for d in data)
        types = Counter(d.get("observation_type") for d in data)
        manuals = Counter(d.get("manual_source") for d in data)
        print(f"\n{name} ({len(data)} cases):")
        print(f"  Difficulty: {dict(sorted(tiers.items()))}")
        print(f"  Types: {dict(sorted(types.items()))}")
        print(f"  Manuals: {dict(sorted(manuals.items()))}")

    # Report
    print(f"\n{'=' * 50}")
    if errors:
        print(f"ERRORS ({len(errors)}):")
        for e in errors:
            print(f"  X {e}")
    if warnings:
        print(f"WARNINGS ({len(warnings)}):")
        for w in warnings:
            print(f"  ! {w}")
    if not errors and not warnings:
        print("All validations passed")
    elif not errors:
        print(f"Passed with {len(warnings)} warning(s)")

    return len(errors) == 0


if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)
