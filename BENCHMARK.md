# Kết quả luyện tập Lab 16

**MockModel đạt 91,69/100 trên toàn bộ 9 brief công khai**, tăng 67,41 điểm so với baseline không bật layer. Cả 9 brief đều qua trace gate và có báo cáo được nộp qua `submit_event`. Sáu brief đạt 100/100 gồm `pub-01`, `pub-02`, `pub-03`, `pub-06`, `pub-07` và `pub-08`.

## Kiểm tra bổ sung bằng Qwen 2.5 7B trên 3 brief đã cải tiến

| Brief được kiểm tra | Điểm | Kết quả |
|---|---:|---|
| `pub-04` · Làm việc từ xa | 100/100 | Dẫn đủ hai nguồn và nêu rõ mâu thuẫn. |
| `pub-05` · Chỉ số kho lạnh | 100/100 | Trích được bằng chứng xác nhận thiếu số liệu. |
| `pub-09` · Số vụ với đối tác mới | 100/100 | Trích đúng thống kê và đưa ra kết luận được chấm `CREDITED`. |

Các lượt trên dùng harness tại commit `e863267`, bật cả 5 layer. Điểm thi chính thức do giảng viên xác định trên bộ đề riêng. [Quy định chấm](phases/README.md)

## Chạy lại bài luyện tập với MockModel

```powershell
py -3.12 scripts/run_practice.py --model mock --layers all --seed 11 --strict --out runs/mock-public-final.json
```
