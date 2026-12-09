"""Per-fold Formal4500 runner or completed-fold pooled aggregator."""
import argparse
from pathlib import Path
from tools.run_scannet_2w5s_pipeline_v1 import aggregate, build_parser, run

if __name__ == "__main__":
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--aggregate-root", type=Path); selector.add_argument("--aggregate-output", type=Path)
    known, _ = selector.parse_known_args()
    if known.aggregate_root:
        if not known.aggregate_output: selector.error("--aggregate-output is required")
        raise SystemExit(aggregate(known.aggregate_root, known.aggregate_output))
    raise SystemExit(run(build_parser(100, False).parse_args()))
