import os
import shutil
import hashlib
import argparse
import datetime
import json
from pathlib import Path

TOLERANCE = 1e-2
MANIFEST_FILENAME = "sync_manifest.json"
BACKUP_DIRNAME = "_sync_backup"  # created next to OLD dataset: <old_parent>/_sync_backup/<timestamp>/
MAX_LISTED = 20  # max RENAME/UPDATE/LABEL lines printed
IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.JPG', '.PNG', '.heic', '.HEIC', '.webp'}


def get_file_hash(filepath):
    """Compute MD5 hash of a file's raw content."""
    if not os.path.exists(filepath):
        return None
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except OSError:
        return None


def labels_are_equal(path1, path2):
    """
    Compare two YOLO label .txt files numerically.
    Sorts boxes by (class_id, first_coord) then compares each float with TOLERANCE.
    """
    def parse_file(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                rows = []
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    rows.append([int(parts[0])] + [float(x) for x in parts[1:]])
            rows.sort(key=lambda r: (r[0], r[1] if len(r) > 1 else 0))
            return rows
        except (OSError, ValueError):
            return None

    r1, r2 = parse_file(path1), parse_file(path2)
    if r1 is None or r2 is None or len(r1) != len(r2):
        return False
    for b1, b2 in zip(r1, r2):
        if b1[0] != b2[0] or len(b1) != len(b2):
            return False
        if any(abs(c1 - c2) > TOLERANCE for c1, c2 in zip(b1[1:], b2[1:])):
            return False
    return True


def labels_match(src_lbl: Path, tgt_lbl: Path) -> bool:
    """Both missing counts as equal; exactly one missing counts as different."""
    if not src_lbl.exists() and not tgt_lbl.exists():
        return True
    if not src_lbl.exists() or not tgt_lbl.exists():
        return False
    return labels_are_equal(str(src_lbl), str(tgt_lbl))


def load_manifest(old_root: Path) -> dict:
    """
    Load sync_manifest.json from old_root.
    Returns a dict: { "rel/path/to/src.jpg": "rel/path/to/dest.jpg" }
    Keys & values are relative to the images/ directory.
    """
    manifest_path = old_root / MANIFEST_FILENAME
    if manifest_path.exists():
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"[!] Warning: Could not read manifest ({e}). Starting fresh.")
    return {}


def manifest_targets(manifest: dict, key: str) -> list:
    """Renamed copies stored for a source name. Value is a str (one copy) or a list (several)."""
    value = manifest.get(key, [])
    return [value] if isinstance(value, str) else list(value)


def add_manifest_target(manifest: dict, key: str, target: str):
    """Keep a single copy as a plain str so older manifests stay readable unchanged."""
    targets = manifest_targets(manifest, key) + [target]
    manifest[key] = targets[0] if len(targets) == 1 else targets


def save_manifest(old_root: Path, manifest: dict, dry_run: bool):
    """Persist manifest to disk (skipped in dry-run)."""
    if dry_run:
        return
    manifest_path = old_root / MANIFEST_FILENAME
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)


def backup_file(path: Path, old_root: Path, backup_root: Path):
    """Copy a file that is about to be overwritten to backup_root, keeping its path relative to old_root."""
    if not path.exists():
        return
    dest = backup_root / path.relative_to(old_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, dest)


def sync_dataset(old_path, new_path, dry_run=True, rename_diff=True, json_out=None):
    """
    Copy NEW subset into OLD dataset. Per image whose name exists in OLD (original name or any
    renamed copy recorded in the manifest), matched by pixels:
      - a copy has the same pixels, same label   -> [SKIP]
      - a copy has the same pixels, label differs -> [LABEL]  overwrite that copy's label (old label backed up)
      - no copy has the same pixels               -> [RENAME] add as <timestamp>_<name> (+ manifest), or
                                                     [UPDATE] overwrite the original-name image with --no-rename
    Returns the summary dict (also written to json_out if given).
    """
    old_root = Path(old_path)
    new_root = Path(new_path)

    if not old_root.exists():
        print(f"[!] Error: Thư mục OLD không tồn tại: {old_path}")
        return None
    if not new_root.exists():
        print(f"[!] Error: Thư mục NEW không tồn tại: {new_path}")
        return None

    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp_prefix = now + "_"
    backup_root = old_root.parent / BACKUP_DIRNAME / f"{now}_{new_root.name}"

    # Load manifest (source_rel -> dest_rel, both relative to images/ dir)
    manifest = load_manifest(old_root)
    manifest_updated = False

    mode = "DRY-RUN" if dry_run else "EXECUTE"
    conflict = "rename + manifest" if rename_diff else "OVERWRITE (--no-rename)"
    print(f"[sync] OLD: {old_path}")
    print(f"[sync] NEW: {new_path}")
    print(f"[sync] Mode: {mode} | Khác nhãn: ghi đè nhãn | Khác ảnh: {conflict} | Manifest: {len(manifest)} mappings")

    lists = {"new": [], "label": [], "rename": [], "update": [], "skip": [], "no_label": []}
    count_listed = 0
    backed_up = False

    new_img_dir = new_root / "images"
    new_lbl_dir = new_root / "labels"

    if not (new_img_dir.exists() and new_lbl_dir.exists()):
        print("[!] Dataset structure not standard (images/labels not found). Skipping sync.")
        return None

    for img_path in sorted(new_img_dir.rglob('*')):
        if img_path.suffix not in IMG_EXTENSIONS:
            continue

        rel_path = img_path.relative_to(new_img_dir)
        rel_key = str(rel_path)
        lbl_rel_path = rel_path.with_suffix('.txt')
        src_lbl = new_lbl_dir / lbl_rel_path
        if not src_lbl.exists():
            lists["no_label"].append(rel_key)

        # A name is not an identity: generic names (img_12.jpg) collide across sources, and earlier
        # syncs may already hold several different images under this name (original + renamed copies).
        # Match by pixels against all of them; only a pixel match counts as "the same image".
        candidates = [rel_path] + [Path(p) for p in manifest_targets(manifest, rel_key)]
        existing = [c for c in candidates if (old_root / "images" / c).exists()]
        src_hash = get_file_hash(img_path)
        match = next((c for c in existing if get_file_hash(old_root / "images" / c) == src_hash), None)

        mapped_rel = match or rel_path
        target_img = old_root / "images" / mapped_rel
        target_lbl = old_root / "labels" / mapped_rel.with_suffix('.txt')

        if not existing:
            status = "[NEW]"
        elif match is not None:
            if labels_match(src_lbl, target_lbl) or not src_lbl.exists():
                # identical, or NEW has no label file: never wipe the OLD label
                status = "[SKIP]"
            else:
                status = "[LABEL]"
        elif rename_diff:
            status = "[RENAME]"
            mapped_rel = rel_path.parent / f"{timestamp_prefix}{rel_path.name}"
            target_img = old_root / "images" / mapped_rel
            target_lbl = old_root / "labels" / mapped_rel.with_suffix('.txt')
            add_manifest_target(manifest, rel_key, str(mapped_rel))
            manifest_updated = True
        else:
            status = "[UPDATE]"  # --no-rename: overwrite the image stored under the original name

        lists[status.strip("[]").lower()].append(rel_key)

        if not dry_run and status != "[SKIP]":
            target_img.parent.mkdir(parents=True, exist_ok=True)
            target_lbl.parent.mkdir(parents=True, exist_ok=True)
            if status in ("[LABEL]", "[UPDATE]"):
                backup_file(target_lbl, old_root, backup_root)
                backed_up = True
            if status == "[UPDATE]":
                backup_file(target_img, old_root, backup_root)
            if status != "[LABEL]":
                shutil.copy2(img_path, target_img)
            if src_lbl.exists():
                shutil.copy2(src_lbl, target_lbl)

        # Only conflicts are worth listing; NEW/SKIP are just counted
        if status in ("[RENAME]", "[UPDATE]", "[LABEL]"):
            count_listed += 1
            if count_listed <= MAX_LISTED:
                print(f"  {status} {rel_path} -> {mapped_rel}")

    if count_listed > MAX_LISTED:
        print(f"  ... and {count_listed - MAX_LISTED} more conflicts")

    if manifest_updated:
        save_manifest(old_root, manifest, dry_run)
        if not dry_run:
            print(f"[sync] Manifest saved: {old_root / MANIFEST_FILENAME}")
    if backed_up:
        print(f"[sync] Backup file cũ bị ghi đè: {backup_root}")
    if lists["no_label"]:
        print(f"[!] {len(lists['no_label'])} ảnh trong NEW không có file nhãn")

    counts = {k: len(v) for k, v in lists.items()}
    total = counts["new"] + counts["label"] + counts["rename"] + counts["update"] + counts["skip"]
    print(f"[sync] {'DRY-RUN' if dry_run else 'DONE'}: Add {counts['new']} | Label {counts['label']} | "
          f"Rename {counts['rename']} | Update {counts['update']} | Skip {counts['skip']} | Total {total}")
    if dry_run:
        print("[TIP] Chạy thử. Thêm --yes để copy thật.")

    summary = {
        "old": str(old_root), "new": str(new_root), "dry_run": dry_run, "rename_diff": rename_diff,
        "counts": counts, "total": total, "lists": lists,
        "backup_dir": str(backup_root) if backed_up else None,
    }
    if json_out:
        with open(json_out, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Sync NEW YOLO subset results into OLD dataset")
    parser.add_argument("--old", default="/home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO", help="Path to OLD dataset")
    parser.add_argument("--new", required=True, help="Path to NEW subset (has images/ and labels/)")
    parser.add_argument("--yes", action="store_true", help="Perform actual copy (otherwise dry-run)")
    parser.add_argument("--no-rename", action="store_true", help="When pixels differ, overwrite OLD image+label (backed up) instead of renaming with a timestamp prefix")
    parser.add_argument("--rename-diff", action="store_true", help=argparse.SUPPRESS)  # kept for backward compatibility; renaming is now the default
    parser.add_argument("--json-out", help="Write a machine-readable summary (counts + file lists) to this path")

    args = parser.parse_args()

    sync_dataset(args.old, args.new, dry_run=not args.yes, rename_diff=not args.no_rename, json_out=args.json_out)


if __name__ == "__main__":
    main()
