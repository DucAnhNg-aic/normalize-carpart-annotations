#!/usr/bin/env python3
"""
Remove a set of images (a "del-*" export: images/ + labels/) from the OLD YOLO dataset.

An OLD image is removed only when its pixels match an image in the remove-set (same MD5),
because generic names (img_12.jpg) collide across sources. Lookup:
  - by name: images/<split>/<stem>.<any ext> in OLD, plus renamed copies recorded in sync_manifest.json
  - --deep:  hash every OLD image to also find copies stored under another name (slow, cached)

Removed files are MOVED to <old_parent>/_sync_backup/<timestamp>_<set>/ (same relative paths),
manifest entries pointing to them are dropped, and their names are removed from val.txt (backed up).
Dry-run unless --yes.
"""
import argparse
import datetime
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".bmp"}
MANIFEST = "sync_manifest.json"
HASH_CACHE = "image_md5_cache.json"  # in <old_parent>/_sync_backup/, keyed by rel path -> [size, mtime, md5]
MAX_LISTED = 20


def md5(path: Path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def images_under(root: Path):
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT]


def label_for(old_root: Path, img_rel: Path):
    """images/train/a.jpg -> labels/train/a.txt"""
    parts = list(img_rel.parts)
    parts[0] = "labels"
    return old_root / Path(*parts).with_suffix(".txt")


def all_old_hashes(old_root: Path):
    """MD5 of every OLD image, reusing a cache for files whose size+mtime did not change."""
    cache_path = old_root.parent / "_sync_backup" / f"{old_root.name}_{HASH_CACHE}"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    out, fresh = defaultdict(list), {}
    imgs = images_under(old_root / "images")
    for i, p in enumerate(imgs, 1):
        rel = str(p.relative_to(old_root))
        st = p.stat()
        hit = cache.get(rel)
        digest = hit[2] if hit and hit[0] == st.st_size and hit[1] == st.st_mtime else md5(p)
        fresh[rel] = [st.st_size, st.st_mtime, digest]
        out[digest].append(Path(rel))
        if i % 10000 == 0:
            print(f"  [deep] hashed {i}/{len(imgs)}", flush=True)
    cache_path.write_text(json.dumps(fresh), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", default="/home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO")
    ap.add_argument("--remove-set", required=True, help="folder with images/ (and labels/) of images to remove")
    ap.add_argument("--yes", action="store_true", help="really move files out (otherwise dry-run)")
    ap.add_argument("--deep", action="store_true", help="also find copies stored under another name (hashes all OLD images)")
    ap.add_argument("--json-out")
    args = ap.parse_args()

    old_root, rm_root = Path(args.old), Path(args.remove_set)
    rm_imgs = images_under(rm_root / "images")
    if not rm_imgs:
        raise SystemExit(f"[!] Không có ảnh trong {rm_root / 'images'} (chưa tải ảnh?)")

    # OLD images by stem, across all splits
    by_stem = defaultdict(list)
    for p in images_under(old_root / "images"):
        by_stem[p.stem].append(p.relative_to(old_root))
    manifest_path = old_root / MANIFEST
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    renamed_by_stem = defaultdict(list)
    for key, val in manifest.items():
        for v in ([val] if isinstance(val, str) else val):
            renamed_by_stem[Path(key).stem].append(Path("images") / v)
    deep = all_old_hashes(old_root) if args.deep else None

    remove, name_diff_pixels, not_found = [], [], []  # remove: (set image, OLD rel path)
    for img in sorted(rm_imgs):
        digest = md5(img)
        named = [c for c in by_stem.get(img.stem, []) + renamed_by_stem.get(img.stem, []) if (old_root / c).exists()]
        matches = [c for c in named if md5(old_root / c) == digest]
        if deep is not None:
            matches += [c for c in deep.get(digest, []) if c not in matches]
        if matches:
            remove += [(img.name, c) for c in matches]
        elif named:
            name_diff_pixels.append(img.name)
        else:
            not_found.append(img.name)

    removed_rel = {str(c) for _, c in remove}
    val_txt = old_root / "val.txt"
    val_lines = val_txt.read_text(encoding="utf-8").splitlines() if val_txt.exists() else []
    removed_names = {Path(r).name for r in removed_rel}
    val_hits = [l for l in val_lines if l.strip() in removed_names]

    mode = "EXECUTE" if args.yes else "DRY-RUN"
    print(f"[remove] OLD: {old_root}\n[remove] SET: {rm_root} ({len(rm_imgs)} ảnh) | Mode: {mode}{' | deep' if args.deep else ''}")
    for src, c in remove[:MAX_LISTED]:
        print(f"  [DEL] {c}" + (f"  (khớp pixel với {src})" if Path(c).name != src else ""))
    if len(remove) > MAX_LISTED:
        print(f"  ... and {len(remove) - MAX_LISTED} more")
    for n in name_diff_pixels[:MAX_LISTED]:
        print(f"  [KEEP] {n}: trùng tên nhưng khác pixel, không xoá")

    backup_root = None
    if args.yes and remove:
        backup_root = old_root.parent / "_sync_backup" / f"{datetime.datetime.now():%Y%m%d_%H%M%S}_{rm_root.name}"
        for _, c in remove:
            for f in (old_root / c, label_for(old_root, c)):
                if f.exists():
                    dest = backup_root / f.relative_to(old_root)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), str(dest))
        # drop manifest targets that were moved out
        changed = False
        for key in list(manifest):
            vals = [manifest[key]] if isinstance(manifest[key], str) else manifest[key]
            keep = [v for v in vals if str(Path("images") / v) not in removed_rel]
            if len(keep) != len(vals):
                changed = True
                if keep:
                    manifest[key] = keep[0] if len(keep) == 1 else keep
                else:
                    del manifest[key]
        if changed:
            shutil.copy2(manifest_path, backup_root / MANIFEST)
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        if val_hits:
            shutil.copy2(val_txt, backup_root / "val.txt")
            val_txt.write_text("\n".join(l for l in val_lines if l.strip() not in removed_names) + "\n", encoding="utf-8")
        print(f"[remove] Đã chuyển file sang: {backup_root}")

    print(f"[remove] {'DONE' if args.yes else 'DRY-RUN'}: Xoá {len(remove)} | Trùng tên khác pixel {len(name_diff_pixels)} | "
          f"Không có trong OLD {len(not_found)} | val.txt {len(val_hits)} dòng")
    if not args.yes:
        print("[TIP] Chạy thử. Thêm --yes để chuyển file ra backup.")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "old": str(old_root), "remove_set": str(rm_root), "dry_run": not args.yes, "deep": args.deep,
            "counts": {"set_images": len(rm_imgs), "remove": len(remove), "name_diff_pixels": len(name_diff_pixels),
                       "not_found": len(not_found), "val_txt": len(val_hits)},
            "lists": {"remove": [str(c) for _, c in remove], "name_diff_pixels": name_diff_pixels, "not_found": not_found},
            "backup_dir": str(backup_root) if backup_root else None,
        }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
