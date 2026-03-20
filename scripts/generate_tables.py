#!/usr/bin/env python
"""
Generate Publication Tables
============================
Produces all tables and figures for the paper.

Usage:
    python scripts/generate_tables.py --results-dir outputs/eval
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    parser = argparse.ArgumentParser(description="Generate ACM-ICL paper tables")
    parser.add_argument("--results-dir", type=str, default="outputs/eval")
    parser.add_argument("--output-dir", type=str, default="outputs/tables")
    args = parser.parse_args()

    from acm_icl.utils import setup_logging
    from acm_icl.evaluation.tables import generate_all_tables

    setup_logging()
    tables = generate_all_tables(args.results_dir, args.output_dir)
    print(f"Generated {len(tables)} tables in {args.output_dir}")
    for name, content in tables.items():
        print(f"\n{'='*60}\n{name}\n{'='*60}")
        print(content[:500] + "..." if len(content) > 500 else content)


if __name__ == "__main__":
    main()
