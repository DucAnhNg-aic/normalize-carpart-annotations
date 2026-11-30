---
name: carpart-data-sync
description: Kiểm tra và sync dữ liệu nhãn car part mới (các subset trong /home/ubuntu/ducanh/New-Data) vào tập train gốc /home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO. Tải ảnh, normalize class, so sánh với tập gốc cho từng subset, ra bảng subset nào sync được / cần kiểm tra, rồi sync đúng subset người dùng chỉ định. Dùng skill này mỗi khi người dùng nhắc tới New-Data, "check data mới", "kiểm tra subset", "sync limo-green", "đẩy data mới vào tập train", chạy pipeline.sh / sync_yolo.sh / compare_yolo, hoặc hỏi tập nào đã sẵn sàng sync — kể cả khi không nói chữ "sync".
---

# Car part data sync

New-Data chứa nhiều subset export từ tool gán nhãn, mỗi subset là một thư mục con có `images.json`, `download_images.py`, `data.yaml`, `labels/train/`. Subset thường là ảnh mới + ảnh cũ được sửa nhãn. Việc của skill: kiểm tra hết các subset một lượt, rồi chỉ sync những subset người dùng ra lệnh.

Đường dẫn:
- Tập gốc (OLD): `/home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO`
- Repo script: `/home/ubuntu/ducanh/normalize-carpart-annotations` (normalize/, sync/)
- Script của skill: `scripts/check_subsets.py` (cùng thư mục với file này)

## Bước 1 — Kiểm tra (an toàn, không đụng tập gốc)

```bash
python3 <skill_dir>/scripts/check_subsets.py                 # mọi subset
python3 <skill_dir>/scripts/check_subsets.py --subsets limo-green   # chỉ vài subset
```

Script làm cho từng subset, song song: tải ảnh → normalize nhãn về schema của tập gốc (sửa tại chỗ trong subset) → `compare_yolo.py` ghi `<subset>/comparison_report.txt` → dry-run sync.

Người dùng quen quyết định sync bằng cách đọc `comparison_report.txt`, nên luôn đưa đường dẫn đầy đủ của report từng subset cạnh bảng kết quả. Sau đó so chéo các subset với nhau. Chạy lại được nhiều lần: ảnh đã tải thì bỏ qua, normalize lần hai không đổi gì.

Ảnh tải mất vài phút cho vài nghìn ảnh; báo người dùng ETA và chạy nền nếu nhiều subset.

Đưa nguyên bảng kết quả cho người dùng (script in ra và lưu `New-Data/_sync_report.md`). Ý nghĩa trạng thái:
- ✅ **sync được**: không có gì bất thường. Ảnh cũ được sửa nhãn là bình thường — đó là mục đích của việc sync.
- ⚠️ **cần kiểm tra**: có ít nhất một trong các lỗi: ảnh tải lỗi (URL S3 hết hạn sau 7 ngày → export lại), normalize dừng vì class lạ, ảnh trùng tên với tập gốc nhưng khác pixel (sync sẽ đổi tên `<timestamp>_<tên>` + ghi manifest — thường là tên chung kiểu `img_12.jpg` trùng giữa các nguồn; cảnh báo để người dùng biết, không phải lỗi), ảnh không có file nhãn, ảnh trùng tên giữa 2 subset nhưng khác nội dung.
- ☑️ **đã sync**: mọi ảnh đã có y hệt trong tập gốc.
- ⏭️ **bỏ qua**: thư mục thiếu file export.

Với subset ⚠️, nêu rõ lý do và đường dẫn log (`<subset>/_sync_logs/`); danh sách đầy đủ ảnh liên quan nằm trong `_sync_report.json` (`renamed`, `relabelled`) và `_sync_logs/sync_dryrun.json`. Khi liệt kê ảnh, dùng đường dẫn đầy đủ. Không tự sửa dữ liệu của subset ⚠️ — người dùng kiểm tra rồi bảo chạy lại.

Rồi dừng, chờ lệnh.

## Bước 2 — Sync (chỉ khi người dùng ra lệnh, đúng các subset được nêu)

Sync ghi vào tập train thật nên chỉ chạy khi người dùng nói rõ tên subset ("sync limo-green", "sync hết mấy tập ✅"). "Sync hết" nghĩa là các tập ✅, không gồm ⚠️ trừ khi người dùng nói rõ.

Với mỗi subset, theo thứ tự:

1. Dry-run lại và so với bảng ở bước 1 (số Add / Label phải khớp; nếu lệch là dữ liệu đã đổi → báo, không sync):
   ```bash
   python3 /home/ubuntu/ducanh/normalize-carpart-annotations/sync/sync_yolo.py --old /home/ubuntu/ducanh/TRAIN_DATA/CarPartSegTrainYOLO --new /home/ubuntu/ducanh/New-Data/<subset>
   ```
2. Sync thật: cùng lệnh, thêm `--yes`.
   - Ảnh mới → copy vào.
   - Cùng pixel, khác nhãn → ghi đè nhãn; nhãn cũ backup ở `/home/ubuntu/ducanh/TRAIN_DATA/_sync_backup/<timestamp>_<subset>/`.
   - So pixel với mọi bản cùng tên đã có (tên gốc + các bản đổi tên trong manifest). Khớp pixel bản nào thì cập nhật nhãn bản đó; không khớp bản nào → thêm mới với tên `<timestamp>_<tên>` + ghi `sync_manifest.json`. Chỉ thêm `--no-rename` (ghi đè ảnh, có backup) khi người dùng yêu cầu.
3. Xác nhận: `python3 <skill_dir>/scripts/check_subsets.py --subsets <subset>` → subset phải về ☑️ đã sync.

Nhiều subset có ảnh trùng tên nhau: subset sync sau sẽ đè subset trước, nên báo người dùng thứ tự trước khi sync.

## Báo cáo sau sync

Mỗi subset một dòng: số ảnh thêm, số nhãn ghi đè, số ảnh đổi tên, đường dẫn backup; tổng ảnh trong `images/train` của tập gốc trước/sau.
