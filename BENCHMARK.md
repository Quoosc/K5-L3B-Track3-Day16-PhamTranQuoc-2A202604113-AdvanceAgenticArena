# Kết quả trên 9 brief công khai của Lab 16

## Cách chạy lại

Hai lượt dùng harness tại commit `e863267`, đủ 5 layer, corpus seed 42, seed chạy từ 11 đến 19 theo thứ tự brief và chế độ lỗi công cụ mặc định. Mỗi điểm trung bình lấy từ cả 9 brief của cùng một lượt chạy. Vòng chấm chính thức dùng bộ đề riêng của giảng viên. [Quy định hai pha](phases/README.md)

**Qwen 2.5 7B.** Lượt đo dùng llama.cpp trên NVIDIA RTX 3060 Laptop qua Vulkan, context 8.192, một slot, temperature 0 và tối đa 1.000 token đầu ra mỗi lần gọi model. Trọng số từ manifest `qwen2.5:7b` có SHA-256 `2bada8a7450677000f678be90653b85d364de7db25eb5ea54136ada5f3933730`. Từ gốc repo, với server cục bộ đã nạp đúng model, chạy trong PowerShell:

```powershell
$env:PYTHONUTF8 = '1'
$env:ARENA_BASE_URL = 'http://127.0.0.1:18164/v1'
$env:ARENA_MODEL = 'qwen2.5:7b'
$env:ARENA_API_KEY = 'local'
py -3.12 scripts/run_practice.py --model real --layers all --seed 11 --prompt-addendum --max-tokens 1000 --strict --entry qwen2.5-7b --out runs/qwen-public-final.json
```

**MockModel.** Lượt đối chứng dùng cấu hình mặc định của bài luyện tập:

```powershell
py -3.12 scripts/run_practice.py --model mock --layers all --seed 11 --strict --entry mock --out runs/mock-public-final.json
```

Các tệp JSON trong `runs/` lưu điểm thô để đối chiếu tại máy. Trường `runs[].detail` giải thích điểm của từng brief theo [rubric](RUBRIC.md).
