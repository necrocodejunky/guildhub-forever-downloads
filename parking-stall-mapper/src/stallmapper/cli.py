"""Command-line interface.

    python build_lot.py "123 Main St, Halifax, NS"          # real address
    python build_lot.py --demo --serve                        # synthetic lot, open the 3D viewer
    python build_lot.py --promote --out out/123-main-st       # QGIS-approved stalls -> 04_verified
    python build_lot.py --serve-only --out out/123-main-st    # re-open the viewer
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import logging
import re
import shutil
import sys
import threading
import webbrowser
from pathlib import Path

from .config import AppConfig

log = logging.getLogger("stallmapper")
WEB_DIR = Path(__file__).resolve().parent / "web"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "lot"


def install_viewer(scene_dir: Path) -> Path:
    scene_dir.mkdir(parents=True, exist_ok=True)
    for f in WEB_DIR.iterdir():
        if f.is_file():
            shutil.copy2(f, scene_dir / f.name)
    return scene_dir / "index.html"


def serve(directory: Path, port: int = 8765, open_browser: bool = True) -> None:
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"\nViewer: {url}   (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="build_lot", description="Detect, score and export parking stalls "
                                "for an address as GeoPackages + a Three.js-ready lot_scene.json.")
    p.add_argument("address", nargs="?", help="Street address to geocode (OSM Nominatim)")
    p.add_argument("--demo", action="store_true", help="Run on a synthetic lot (no network needed)")
    p.add_argument("--seed", type=int, default=7, help="Synthetic lot random seed (--demo)")
    p.add_argument("-c", "--config", type=Path, default=Path("config.yaml"))
    p.add_argument("-o", "--out", type=Path, help="Workspace folder (default: out/<address-slug>)")
    p.add_argument("--radius", type=float, help="Search radius around the address in metres")
    p.add_argument("--all-lots", action="store_true", help="Process every lot in the radius")
    p.add_argument("--threshold", type=float, help="Review threshold (default from config, 0.85)")
    p.add_argument("--auto-verify", action="store_true",
                   help="Append lots that pass every check to 04_verified (append-only)")
    p.add_argument("--promote", action="store_true",
                   help="Copy APPROVED/CORRECTED stalls from 03_review into 04_verified and exit")
    p.add_argument("--serve", action="store_true", help="Serve the 3D viewer after building")
    p.add_argument("--serve-only", action="store_true", help="Only serve an existing scene")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("pyogrio").setLevel(logging.WARNING)
    cfg = AppConfig.load(args.config) if args.config.exists() else AppConfig()
    if not args.config.exists():
        log.warning("Config %s not found; using built-in defaults", args.config)
    if args.radius:
        cfg.aoi.search_radius_m = args.radius
    if args.all_lots:
        cfg.aoi.all_lots = True
    if args.threshold is not None:
        cfg.scoring.review_threshold = args.threshold
    if args.auto_verify:
        cfg.output.auto_verify = True

    base = cfg.output.workspace if args.config.exists() else Path("out")
    if args.out:
        ws = args.out
    elif args.demo:
        ws = base / "demo"
    elif args.address:
        ws = base / _slug(args.address)
    else:
        ws = None
    if ws is None:
        build_parser().print_help()
        return 2
    ws = ws.resolve()
    scene_dir = ws / "05_scene"

    if args.promote:
        from .export import promote_reviewed

        n_ok, n_new = promote_reviewed(ws)
        print(f"Reviewed stalls approved: {n_ok}; newly appended to 04_verified: {n_new}")
        return 0
    if args.serve_only:
        if not (scene_dir / "lot_scene.json").exists():
            print(f"No scene at {scene_dir}", file=sys.stderr)
            return 1
        install_viewer(scene_dir)
        serve(scene_dir, args.port, not args.no_browser)
        return 0

    from .pipeline import run_address, run_demo

    if args.demo:
        summ = run_demo(cfg, ws, seed=args.seed)
    elif args.address:
        summ = run_address(args.address, cfg, ws)
    else:
        build_parser().print_help()
        return 2
    if summ.scene_path is None:
        print("No stalls produced (see log).", file=sys.stderr)
        return 1
    install_viewer(scene_dir)

    print("\n=== stallmapper summary ===")
    print(f"run_id            {summ.run_id}")
    print(f"lots / stalls     {summ.n_lots} / {summ.n_stalls}")
    print(f"needs review      {summ.n_review}  -> {ws / '03_review' / 'needs_review.gpkg'}")
    if summ.n_verified_appended:
        print(f"auto-verified     {summ.n_verified_appended}  -> {ws / '04_verified' / 'verified.gpkg'}")
    print(f"detections        {ws / '02_detections' / 'detections.gpkg'}")
    print(f"3D scene          {summ.scene_path}")
    for w in summ.gsd_warnings:
        print(f"WARNING           {w}")
    if summ.metrics:
        print(f"demo accuracy     {json.dumps(summ.metrics)}")
    if args.serve:
        serve(scene_dir, args.port, not args.no_browser)
    else:
        print(f"\nOpen the viewer:  python build_lot.py --serve-only --out \"{ws}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
