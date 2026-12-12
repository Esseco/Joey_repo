"""python -m mlip_kit.md.benchmark {speed,ehull,validate} CONFIG.yaml."""
import argparse
import gc
import json
import sys

from .config import load_config


def main(argv=None):
    """CLI; validate never loads models, runs MD, or creates output files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("speed", "ehull", "validate"))
    parser.add_argument("config")
    parser.add_argument("--model", action="append", help="Configured model ID; repeat for a subset")
    args = parser.parse_args(argv)
    try:
        if args.mode == "validate":
            print(json.dumps(load_config(args.config), ensure_ascii=False, indent=2))
            return 0
        from .runner import run_benchmark
        result = run_benchmark(args.config, args.mode, args.model)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result["failed"] else 0
    except Exception as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")


def _run_cli():
    try:
        exit_code = main()
    finally:
        # A dedicated CLI process can release its Kokkos runtime after all models.
        symmetrix = sys.modules.get("symmetrix")
        is_initialized = getattr(symmetrix, "_kokkos_is_initialized", None)
        finalize = getattr(symmetrix, "_finalize_kokkos", None)
        if is_initialized is not None and finalize is not None and is_initialized():
            gc.collect()
            finalize()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    _run_cli()
