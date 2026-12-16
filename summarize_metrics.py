"""Read a saved Ultralytics detector log without loading the model."""
from pathlib import Path
import csv
from decimal import Decimal, ROUND_HALF_UP


def main():
    csv_path = Path(__file__).resolve().parent / "metrics" / "results.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, skipinitialspace=True))
    if not rows or [int(row["epoch"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Expected a non-empty, sequential epoch log starting at 1")
    print(f"Epochs: {len(rows)}")
    keys = ("precision", "recall", "mAP50", "mAP50-95")
    for key in keys:
        column = f"metrics/{key}(B)"
        values = [Decimal(row[column]) for row in rows]
        if not all(0 <= value <= 1 for value in values):
            raise ValueError(f"Out-of-range detection metric: {key}")
        top = max(values)
        last = values[-1].quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
        print(f"{key}: last={last}, max={top} (epoch {values.index(top)+1})")


if __name__ == "__main__":
    main()
