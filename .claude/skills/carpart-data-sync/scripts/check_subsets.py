#!/usr/bin/env python3
"""
Check every subset in New-Data before syncing into the car-part training set.
Folders named del-* are removal sets: images to take out of the training set (see delete/remove_yolo.py).

Per subset (in parallel): download images -> normalize labels to the training schema ->
dry-run sync (what would be added / relabelled / renamed). Then cross-check subsets against
each other, and print one status table. Nothing in the training set is touched.

Usage:
  python3 check_subsets.py [--subsets limo-green vf-president] [--new-root ...] [--old ...]
Outputs:
  <new-root>/_sync_report.md, <new-root>/_sync_report.json, <subset>/_sync_logs/*.log
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path("/home/ubuntu/ducanh/normalize-carpart-annotations")
NORMALIZE = REPO / "normalize" / "normalize_annotations_yolo.py"
SYNC = REPO / "sync" / "sync_yolo.py"
COMPARE = REPO / "compare" / "compare_yolo.py"
REMOVE = REPO / "delete" / "remove_yolo.py"
REMOVE_PREFIX = "del-"  # New-Data/del-<x>: images to remove from the training set
DEFAULT_NEW_ROOT = Path("/home/ubuntu/ducanh/New-Data")
DEFAULT_OLD = Path("/home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
REQUIRED = ["images.json", "labels", "data.yaml", "download_images.py"]

sys.path.insert(0, str(SYNC.parent))
from sync_yolo import labels_are_equal  # noqa: E402  (same tolerance as the real sync)


def run(cmd, cwd, log_path):
    """Run a step, keep its full output in a log file, return (exit_code, output)."""
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    log_path.write_text(out, encoding="utf-8")
    return proc.returncode, out


def image_files(subset: Path):
    img_dir = subset / "images"
    if not img_dir.exists():
        return []
    return [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT]


def strip_img_ext(name: str) -> str:
    p = Path(name)
    return p.stem if p.suffix.lower() in IMG_EXT | {".gif", ".bmp", ".tiff", ".svg"} else name


def check_removal(subset: Path, old: Path, r: dict, logs: Path, deep: bool):
    """del-* folder: images to take OUT of the training set. Dry-run remove_yolo.py, no normalize/compare."""
    r["kind"] = "remove"
    dry_json = logs / "remove_dryrun.json"
    cmd = [sys.executable, str(REMOVE), "--old", str(old), "--remove-set", str(subset), "--json-out", str(dry_json)]
    code, _ = run(cmd + (["--deep"] if deep else []), subset, logs / "remove_dryrun.log")
    if code != 0 or not dry_json.exists():
        r["warnings"].append("remove dry-run lỗi, xem remove_dryrun.log")
        return r
    dry = json.loads(dry_json.read_text(encoding="utf-8"))
    r["counts"].update(dry["counts"])
    r["deep"] = deep
    if dry["counts"]["name_diff_pixels"]:
        r["warnings"].append(f"{dry['counts']['name_diff_pixels']} ảnh trùng tên trong tập gốc nhưng khác pixel (sẽ KHÔNG xoá)")
    return r


def check_subset(subset: Path, old: Path, deep: bool = False):
    r = {"name": subset.name, "path": str(subset), "warnings": [], "counts": {}, "logs": str(subset / "_sync_logs")}
    missing = [f for f in REQUIRED if not (subset / f).exists()]
    if missing:
        r["status"] = "skipped"
        r["warnings"].append(f"thiếu {', '.join(missing)} (chưa export xong?)")
        return r
    logs = subset / "_sync_logs"
    logs.mkdir(exist_ok=True)

    # 1. Download (script skips files already present, so reruns are cheap)
    code, out = run([sys.executable, "download_images.py"], subset, logs / "download.log")
    # download_images.py appends an extension unless the name already ends with an image one,
    # so only strip a real image extension: names like "1760648022792.2937a" keep their dots.
    expected = {strip_img_ext(i["name"]) for i in json.loads((subset / "images.json").read_text(encoding="utf-8"))}
    have = {p.stem for p in image_files(subset)}
    lost = sorted(expected - have)
    r["counts"]["images_expected"] = len(expected)
    r["counts"]["images_downloaded"] = len(expected & have)
    if lost:
        hint = " — URL S3 có thể đã hết hạn (7 ngày), cần export lại" if ("403" in out or "Forbidden" in out) else ""
        r["warnings"].append(f"{len(lost)} ảnh tải lỗi{hint} (vd: {', '.join(lost[:3])})")

    if subset.name.startswith(REMOVE_PREFIX):
        return check_removal(subset, old, r, logs, deep)

    # 2. Normalize this subset only, so one bad subset never blocks the others
    code, out = run([sys.executable, str(NORMALIZE), "--root-dir", str(subset), "--reference-yaml", str(old / "data.yaml")],
                    subset, logs / "normalize.log")
    errors = [l.split("ERROR: ", 1)[1] for l in out.splitlines() if "ERROR: " in l]
    removed = [l.split("Removed: ", 1)[1] for l in out.splitlines() if "Removed: " in l]
    if removed:
        r["normalize_removed"] = removed[0]
    if code != 0:
        r["status"] = "warn"
        r["warnings"].append("normalize dừng: " + ("; ".join(errors) or f"exit {code}, xem normalize.log"))
        return r

    # 3. The same comparison report the user reads after pipeline.sh, one per subset
    report = subset / "comparison_report.txt"
    run([sys.executable, str(COMPARE), str(old), str(subset), "--output", str(report)], subset, logs / "compare.log")
    if report.exists():
        r["comparison_report"] = str(report)

    # 4. Dry-run sync = exactly what the real sync would do
    dry_json = logs / "sync_dryrun.json"
    code, _ = run([sys.executable, str(SYNC), "--old", str(old), "--new", str(subset), "--json-out", str(dry_json)],
                  subset, logs / "sync_dryrun.log")
    if code != 0 or not dry_json.exists():
        r["status"] = "warn"
        r["warnings"].append("sync dry-run lỗi, xem sync_dryrun.log")
        return r
    dry = json.loads(dry_json.read_text(encoding="utf-8"))
    r["counts"].update(dry["counts"])
    r["relabelled"] = dry["lists"]["label"]
    r["renamed"] = dry["lists"]["rename"]
    if dry["counts"]["rename"]:
        r["warnings"].append(f"{dry['counts']['rename']} ảnh trùng tên nhưng khác pixel (sẽ bị đổi tên <timestamp>_)")
    if dry["counts"]["no_label"]:
        r["warnings"].append(f"{dry['counts']['no_label']} ảnh không có file nhãn")
    return r


def md5(path: Path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def cross_conflicts(subsets):
    """Same image name in 2+ subsets with different pixels or labels -> whichever syncs last wins."""
    seen = {}
    for s in subsets:
        for img in image_files(s):
            rel = img.relative_to(s / "images")
            seen.setdefault(str(rel), []).append((s, img, s / "labels" / rel.with_suffix(".txt")))
    conflicts = {}
    for rel, items in seen.items():
        if len(items) < 2:
            continue
        s0, img0, lbl0 = items[0]
        for s, img, lbl in items[1:]:
            same_lbl = (not lbl0.exists() and not lbl.exists()) or (
                lbl0.exists() and lbl.exists() and labels_are_equal(str(lbl0), str(lbl)))
            if md5(img0) != md5(img) or not same_lbl:
                for x in items:
                    conflicts.setdefault(x[0].name, set()).add(rel)
    return conflicts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new-root", type=Path, default=DEFAULT_NEW_ROOT)
    ap.add_argument("--old", type=Path, default=DEFAULT_OLD)
    ap.add_argument("--subsets", nargs="*", help="only these subset folder names (default: all)")
    ap.add_argument("--deep", action="store_true",
                    help=f"{REMOVE_PREFIX}* sets: also find copies under another name (hashes all OLD images, ~minutes first time)")
    args = ap.parse_args()

    subsets = sorted(p for p in args.new_root.iterdir() if p.is_dir() and not p.name.startswith(("_", ".")))
    if args.subsets:
        subsets = [p for p in subsets if p.name in args.subsets]
    if not subsets:
        sys.exit(f"Không thấy subset nào trong {args.new_root}")

    t0 = time.time()
    print(f"Kiểm tra {len(subsets)} subset: {', '.join(p.name for p in subsets)}", flush=True)
    with ThreadPoolExecutor(max_workers=min(4, len(subsets))) as ex:
        futures = {ex.submit(check_subset, s, args.old, args.deep): s for s in subsets}
        results = []
        for f, s in futures.items():
            results.append(f.result())
            print(f"  xong {s.name} ({time.time() - t0:.0f}s)", flush=True)

    adds = [r for r in results if r.get("kind") != "remove"]
    removes = [r for r in results if r.get("kind") == "remove"]

    ready_dirs = [Path(r["path"]) for r in adds if r.get("status") != "skipped"]
    for name, rels in cross_conflicts(ready_dirs).items():
        r = next(x for x in adds if x["name"] == name)
        r["warnings"].append(f"{len(rels)} ảnh trùng tên với subset khác nhưng khác nội dung (vd: {', '.join(sorted(rels)[:3])})")

    for r in results:
        if r.get("status") == "skipped":
            continue
        c = r["counts"]
        todo = c.get("remove", 0) if r in removes else c.get("new", 0) + c.get("label", 0) + c.get("rename", 0) + c.get("update", 0)
        r["status"] = "warn" if r["warnings"] else ("ready" if todo else "synced")

    parts = []
    if adds:
        icon = {"ready": "✅ sync được", "warn": "⚠️ cần kiểm tra", "synced": "☑️ đã sync, không còn gì mới", "skipped": "⏭️ bỏ qua"}
        lines = ["| Subset | Ảnh | Mới | Sửa nhãn | Trùng y hệt | Trạng thái | Lý do |", "|---|---|---|---|---|---|---|"]
        for r in adds:
            c = r["counts"]
            img = f"{c.get('images_downloaded', '-')}/{c.get('images_expected', '-')}"
            lines.append(f"| {r['name']} | {img} | {c.get('new', '-')} | {c.get('label', '-')} | {c.get('skip', '-')} | "
                         f"{icon[r['status']]} | {'; '.join(r['warnings'])} |")
        parts.append("\n".join(lines))
    if removes:
        icon = {"ready": "🗑️ xoá được", "warn": "⚠️ cần kiểm tra", "synced": "☑️ không còn ảnh nào để xoá", "skipped": "⏭️ bỏ qua"}
        lines = ["**Tập xoá** (khớp pixel mới xoá)", "",
                 "| Tập xoá | Ảnh | Sẽ xoá | Không có trong tập gốc | Trùng tên khác pixel | Trạng thái | Lý do |",
                 "|---|---|---|---|---|---|---|"]
        for r in removes:
            c = r["counts"]
            img = f"{c.get('images_downloaded', '-')}/{c.get('images_expected', '-')}"
            nf = f"{c.get('not_found', '-')}" + ("" if r.get("deep") or not c.get("not_found") else " (chưa --deep)")
            lines.append(f"| {r['name']} | {img} | {c.get('remove', '-')} | {nf} | {c.get('name_diff_pixels', '-')} | "
                         f"{icon[r['status']]} | {'; '.join(r['warnings'])} |")
        parts.append("\n".join(lines))

    extra = []
    for r in results:
        if r.get("comparison_report"):
            extra.append(f"- {r['name']}: report so sánh {r['comparison_report']}")
        if r.get("normalize_removed"):
            extra.append(f"- {r['name']}: normalize đã bỏ {r['normalize_removed']}")
        if r.get("kind") == "remove" and r.get("status") != "skipped":
            extra.append(f"- {r['name']}: danh sách ảnh {r['logs']}/remove_dryrun.json")
    report_md = "\n\n".join(parts) + ("\n\n" + "\n".join(extra) if extra else "") + f"\n\nOLD: {args.old}\nLogs: <subset>/_sync_logs/\n"

    (args.new_root / "_sync_report.md").write_text(report_md, encoding="utf-8")
    (args.new_root / "_sync_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + report_md)
    print(f"Report: {args.new_root / '_sync_report.md'} | {args.new_root / '_sync_report.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
