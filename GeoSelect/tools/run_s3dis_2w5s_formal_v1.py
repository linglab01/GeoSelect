"""Frozen S3DIS 2w5s Formal3000 wrapper; never starts without explicit invocation."""
from tools.run_s3dis_2w5s_pipeline_v1 import build_parser, run

if __name__ == "__main__":
    raise SystemExit(run(build_parser(100, False).parse_args()))
