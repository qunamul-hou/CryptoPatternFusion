import argparse
import json
from pathlib import Path

from .data import download
from .experiment import report, run, validate


def main():
    parser = argparse.ArgumentParser(description="CryptoPatternFusion reproducible research")
    parser.add_argument("command", choices=["download", "run", "report",
                        "walkforward-download", "walkforward-run", "walkforward-report", "walkforward-cost-report", "deep-run",
                        "pattern-run", "pattern-report", "pattern-predict", "pattern-deep-run", "pattern-ssl-prepare", "pattern-ssl-run"])
    parser.add_argument("--config")
    parser.add_argument("--baseline-run", help="Completed CPU artifact directory, required for deep-run")
    parser.add_argument("--run-dir", help="Completed artifact directory for pattern-report/pattern-predict")
    parser.add_argument("--input", help="samples.json input for pattern-predict")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.command in ("pattern-report", "pattern-predict"):
        if not args.run_dir or (args.command == "pattern-predict" and not args.input):
            parser.error("pattern-report needs --run-dir; pattern-predict also needs --input")
        from .patterns import predict, report_run
        run_dir = Path(args.run_dir)
        run_dir = run_dir if run_dir.is_absolute() else root / run_dir
        if args.command == "pattern-report":
            report_run(run_dir)
        else:
            input_path = Path(args.input)
            predict(run_dir, input_path if input_path.is_absolute() else root / input_path, root)
        return
    defaults = {"pattern-run":"configs/pattern_smoke_v1.json", "pattern-deep-run":"configs/pattern_tcn_smoke_v1.json",
                "pattern-ssl-prepare":"configs/pattern_ssl_smoke_v1.json", "pattern-ssl-run":"configs/pattern_ssl_smoke_v1.json"}
    config_path = Path(args.config or defaults.get(args.command,"configs/pilot.json"))
    if not config_path.is_absolute():
        config_path = root / config_path
    config = json.loads(config_path.read_text())
    if args.command=="pattern-ssl-prepare":
        from .pattern_ssl_data import prepare
        prepare(config,root)
        return
    if args.command=="pattern-ssl-run":
        try:
            from .pattern_ssl import run as run_ssl
        except ModuleNotFoundError as error:
            if error.name=="torch":
                parser.error("pattern-ssl-run requires PyTorch; see docs/形态自监督对照_2026-11-20.md")
            raise
        run_ssl(config,root)
        return
    if args.command == "pattern-deep-run":
        try:
            from .pattern_deep import run as run_pattern_deep
        except ModuleNotFoundError as error:
            if error.name == "torch":
                parser.error("pattern-deep-run requires PyTorch; see docs/形态PatchTST对照_2026-11-20.md or docs/形态TCN云端第一步_2026-11-12.md")
            raise
        run_pattern_deep(config, root)
        return
    if args.command == "pattern-run":
        from .patterns import run as run_patterns
        run_patterns(config, root)
        return
    if args.command == "deep-run":
        if not args.baseline_run:
            parser.error("deep-run requires --baseline-run")
        from .deep import run as run_deep
        baseline = Path(args.baseline_run)
        run_deep(config, baseline if baseline.is_absolute() else root / baseline, root)
        return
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
