import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT_FILES = {
    "Zero-shot": ROOT / "results" / "zero_shot.csv",
    "Few-shot": ROOT / "results" / "few_shot.csv",
}
REQUIRED_FIELDS = {"exact_match", "elapsed_seconds"}


def summarize(path: Path) -> tuple[int, int, float]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not REQUIRED_FIELDS.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} is missing required result columns")

        rows = list(reader)

    if not rows:
        raise ValueError(f"{path} contains no results")

    matches = sum(row["exact_match"].strip().lower() == "true" for row in rows)
    try:
        average_seconds = sum(
            float(row["elapsed_seconds"]) for row in rows
        ) / len(rows)
    except ValueError as error:
        raise ValueError(f"{path} contains an invalid elapsed time") from error

    return matches, len(rows), average_seconds


def main() -> None:
    print("Prompt condition | Exact matches | Accuracy | Mean response time")
    print("-" * 67)
    for condition, path in RESULT_FILES.items():
        matches, total, average_seconds = summarize(path)
        accuracy = matches / total * 100
        print(
            f"{condition:<16} | {matches:>2}/{total:<2}          | "
            f"{accuracy:>5.1f}%   | {average_seconds:.2f} seconds"
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
