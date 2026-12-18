#!/usr/bin/env python3
"""Entry point: python build_lot.py "123 Main St, Halifax, NS"   |   python build_lot.py --demo --serve"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from stallmapper.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
