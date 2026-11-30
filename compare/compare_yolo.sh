#!/bin/bash

# Cấu hình: Ưu tiên tham số truyền vào, nếu không có thì dùng mặc định
OLD_PATH="${1:-/home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO}"
NEW_PATH="${2:-/home/ubuntu/ducanh/New-Data}"

python "$(dirname "$0")/compare_yolo.py" "$OLD_PATH" "$NEW_PATH"
