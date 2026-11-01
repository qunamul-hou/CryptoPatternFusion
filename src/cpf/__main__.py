import argparse
import json
from pathlib import Path

from .data import download
from .experiment import report, run, validate


def main():
    parser = argparse.ArgumentParser(description="CryptoPatternFusion CPU pilot")
    parser.add_argument("command", choices=["download", "run", "report",
                        "walkforward-download", "walkforward-run", "walkforward-report"])
    parser.add_argument("--config", default="configs/pilot.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = root / config_path
    config = json.loads(config_path.read_text())
    if args.command.startswith("walkforward-"):
        from .walkforward import execute
        execute(args.command.removeprefix("walkforward-"), config, root)
        return
    validate(config)
    if args.command == "report":
        report(config, root)
        return
    result = download(config, root) if args.command == "download" else run(config, root)
    print(f"Verified {len(result['objects'])} official objects" if args.command == "download" else f"Completed: {result}")


if __name__ == "__main__":
    main()
