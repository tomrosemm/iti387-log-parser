import argparse
import csv
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "codellama:7b"
DEFAULT_URL = "http://localhost:11434"
TIMEOUT_SECONDS = 300


def load_test_cases(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_fields = {"message", "expected_template"}
        if not required_fields.issubset(reader.fieldnames or []):
            raise ValueError(
                f"{path} must have these columns: message, expected_template"
            )

        cases = []
        for line_number, row in enumerate(reader, start=2):
            message = (row.get("message") or "").strip()
            expected = (row.get("expected_template") or "").strip()
            if not message or not expected:
                raise ValueError(
                    f"{path}:{line_number} has an empty message or expected template"
                )
            cases.append({"message": message, "expected_template": expected})

    if not cases:
        raise ValueError(f"{path} contains no test cases")
    return cases


def request_template(prompt: str, model: str, base_url: str) -> str:
    request_body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
    ).encode("utf-8")
    request = Request(
        f"{base_url.rstrip('/')}/api/generate",
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {details}") from error
    except URLError as error:
        raise RuntimeError(
            f"Could not connect to Ollama at {base_url}: {error.reason}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError("Ollama returned an unexpected response format")
    generated = result.get("response")
    if not isinstance(generated, str):
        raise ValueError("Ollama response did not contain a text 'response' field")
    return generated


def run_condition(
    condition: str, model: str, base_url: str, cases: list[dict[str, str]]
) -> Path:
    prompt_path = ROOT / "prompts" / f"{condition}_shot.txt"
    prompt_template = prompt_path.read_text(encoding="utf-8")
    output_path = ROOT / "results" / f"{condition}_shot.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        fields = [
            "message",
            "expected_template",
            "raw_response",
            "exact_match",
            "elapsed_seconds",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for index, case in enumerate(cases, start=1):
            prompt = prompt_template.replace("{message}", case["message"])
            started_at = time.perf_counter()
            raw_response = request_template(prompt, model, base_url)
            elapsed = time.perf_counter() - started_at
            exact_match = raw_response.strip() == case["expected_template"]

            writer.writerow(
                {
                    **case,
                    "raw_response": raw_response,
                    "exact_match": str(exact_match).lower(),
                    "elapsed_seconds": f"{elapsed:.3f}",
                }
            )
            file.flush()
            print(f"[{condition} {index}/{len(cases)}] {case['message']}")
            print(f"  expected: {case['expected_template']}")
            print(f"  response: {raw_response.strip()}")
            print(f"  exact match: {'yes' if exact_match else 'no'}")
            print(f"  time: {elapsed:.2f} seconds")

    print(f"Saved raw {condition}-shot results to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare zero-shot and few-shot log template extraction."
    )
    parser.add_argument(
        "--mode",
        choices=("zero", "few", "both"),
        default="both",
        help="Which prompt condition to run (default: both).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help=f"Ollama server URL (default: {DEFAULT_URL}).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "test_cases.csv",
        help="CSV file containing messages and expected templates.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = load_test_cases(args.data)
    conditions = ("zero", "few") if args.mode == "both" else (args.mode,)

    for condition in conditions:
        run_condition(condition, args.model, args.url, cases)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
