# AphroDiag Engine

Chuyển video tiếng Anh thành video có giọng đọc và phụ đề tiếng Việt: ASR → dịch → TTS → căn thời gian → xuất MKV/MP4. Video gốc được giữ nguyên.

Frontend nằm trong `web/`, backend Python chạy riêng. Người dùng chọn video, giọng nam/nữ và chế độ lồng tiếng hoặc voice-over; có tiến độ, lịch sử, hủy và thử lại. Trang `/admin` quản lý provider, model và khóa API.

TTS trên web hỗ trợ VieNeu hoặc VoxCPM2, người dùng chọn tại **Bộ tạo giọng** cho từng video. Trang `/admin` chỉ cấu hình model/runtime và API. VoxCPM2 cần binary GPU và model GGUF riêng; cách mount trong Docker ở [DEPLOYMENT.md](DEPLOYMENT.md).

## Backend GPU

Chọn file theo GPU server, build context là root repo:

- `docker-compose.nvidia.yml`: CUDA, faster-whisper, VieNeu, NVENC.
- `docker-compose.intel.yml`: OpenVINO cho ASR, OPUS và graph TTS/codec; VAAPI.
- `docker-compose.amd.yml`: PyTorch ROCm cho Whisper, OPUS và VieNeu; VAAPI.

Các profile dùng `deploy/gpu.toml`, kiểm tra GPU trước khi mở API và không fallback sang CPU. Chỉ GPU/driver được runtime tương ứng hỗ trợ mới chạy được. CPU vẫn xử lý I/O và tiền/hậu xử lý. Thông số runtime, biến môi trường và hợp đồng API ở [DEPLOYMENT.md](DEPLOYMENT.md).

## Localhost

Cần Python 3.11–3.13, uv và FFmpeg. Môi trường local mặc định dùng CPU:

```bash
uv sync --locked --no-dev --extra translate --extra asr --extra vieneu
uv run --no-sync jellydub web --open
```

Mở `http://127.0.0.1:8770`. Lần đầu cần mạng để tải model. Bản Docker CPU chỉ được chọn tường minh qua `docker-compose.cpu.yml`.

## CLI

```bash
uv run --no-sync jellydub auto "video.mp4" --out-dir output
```

`auto` chỉ nhận video tiếng Anh, không cần SRT hoặc bước nghe thử. Mặc định xuất MKV và SRT; bật MP4 trong cấu hình nếu cần. MKV giữ các track gốc riêng và đặt track giọng Việt làm mặc định. Chạy lại cùng lệnh để tái sử dụng cache hợp lệ.

Kiểm tra thành phần bằng `jellydub doctor`; xem lệnh và tham số bằng `jellydub --help`. Cấu hình local ở [jellydub.example.toml](jellydub.example.toml); cấu hình dịch qua Agent API ở [examples/web-agent-api.toml](examples/web-agent-api.toml).

## Kiểm tra

```bash
uv sync --locked --group dev --extra translate --extra asr --extra vieneu
uv run --no-sync pytest -q
```

Test kỹ thuật không thay thế nghiệm thu chất lượng bản dịch/giọng đọc hoặc kiểm tra trên GPU server đích.

Mã nguồn MIT; thư viện, model và dịch vụ có điều khoản riêng. Xem [LICENSES-THIRD-PARTY.md](LICENSES-THIRD-PARTY.md).
