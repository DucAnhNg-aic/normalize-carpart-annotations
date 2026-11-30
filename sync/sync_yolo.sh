#!/bin/bash

# Cấu hình mặc định sẽ được ghi đè nếu có tham số truyền vào
OLD_DEFAULT="/home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO"
NEW_DEFAULT="/home/ubuntu/ducanh/New-Data"

print_options() {
    cat <<'EOF'
Cách dùng: bash sync/sync_yolo.sh [--yes] [--no-rename] [OLD_PATH] [NEW_PATH]
  (không cờ)    Chạy thử (dry-run), không copy gì
  --yes         Copy thật. Ảnh trùng tên:
                  - cùng pixel, khác nhãn -> ghi đè nhãn (nhãn cũ backup vào _sync_backup/)
                  - khác pixel            -> đổi tên <timestamp>_<tên> + sync_manifest.json
  --no-rename   Khác pixel thì ghi đè ảnh+nhãn (bản cũ backup vào _sync_backup/), dùng kèm --yes
  -h, --help    Chỉ in hướng dẫn này
EOF
}

YES_FLAG=""
NO_RENAME_FLAG=""

# Parse flags
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --yes)
            YES_FLAG="--yes"
            shift
            ;;
        --no-rename)
            NO_RENAME_FLAG="--no-rename"
            shift
            ;;
        --rename-diff)
            # Rename is now the default; flag kept so old commands still work
            shift
            ;;
        -h|--help)
            print_options
            exit 0
            ;;
        -*)
            echo "[!] Unknown option: $1"
            print_options
            exit 1
            ;;
        *)
            break
            ;;
    esac
done

OLD_PATH="${1:-$OLD_DEFAULT}"
NEW_PATH="${2:-$NEW_DEFAULT}"

echo "[options] --yes: copy thật (khác nhãn -> ghi đè nhãn, khác ảnh -> rename) | --no-rename: khác ảnh cũng ghi đè | -h: chi tiết"

python3 /home/ubuntu/ducanh/normalize-carpart-annotations/sync/sync_yolo.py --old "$OLD_PATH" --new "$NEW_PATH" $YES_FLAG $NO_RENAME_FLAG
