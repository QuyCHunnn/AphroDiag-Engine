# Runtime và cấu hình

Frontend là static HTML/CSS/JS trong `web/`, có thể chạy trên Vercel. Backend Python/FFmpeg xử lý video, nghe cổng nội bộ `8770`; HTTPS do reverse proxy của hạ tầng cung cấp. Không có bước deploy tự động hoặc thông tin máy cá nhân trong cấu hình backend.

## Container

Dùng `docker-compose.nvidia.yml`, `docker-compose.intel.yml` hoặc `docker-compose.amd.yml`; các file kế thừa service/volume/logging từ `docker-compose.yml`. Docker targets tương ứng là `nvidia`, `intel`, `amd`; target mặc định là NVIDIA. CPU là opt-in riêng qua target `cpu` và `docker-compose.cpu.yml`.

NVIDIA cần NVIDIA Container Toolkit, driver tương thích CUDA 12.6 và quyền `compute,utility,video`. Intel/AMD cần `/dev/dri`; AMD cần thêm `/dev/kfd`, hỗ trợ ROCm 7.2. Đặt `GPU_RENDER_GID`, `GPU_VIDEO_GID` theo nhóm thiết bị host. `JELLYDUB_VAAPI_DEVICE` chọn render node, mặc định `/dev/dri/renderD128`. Driver OpenCL/VAAPI trong image phải hỗ trợ GPU host.

`python -m jellydub.gpu` kiểm tra phép tính GPU thật và thử encoder trước khi mở API. `--check` chỉ kiểm tra runtime/encoder, không tải hoặc nghiệm thu model. GPU image đã cài Torch theo hãng; không chạy `uv sync` khi khởi động vì cấu hình phát triển dùng wheel CPU.

`deploy/gpu.toml` bật `gpu_required=true`: từ chối CPU và cấu hình không tương thích, dùng VieNeu fp32/preset voices. Không bật TTS API hoặc voice cloning trong profile này. OPUS có thể thay bằng provider dịch qua API. Model tải khi cần; healthcheck `/api/health` không chứng nhận model đã tải hoặc video đã chạy thành công.

Intel dùng OpenVINO cho ASR, OPUS và các graph TTS/codec. OPUS cần export model lần đầu bằng CPU. I/O, VAD, phoneme, sampling/output heads NumPy, decode/filter phụ đề/audio vẫn có phần CPU; không phải toàn bộ chương trình chỉ chạy trên GPU. MKV copy video; MP4 dùng NVENC/VAAPI. Card không có encoder H.264 có thể đặt `mp4=false` để chỉ xuất MKV.

## Biến môi trường

- `JELLYDUB_API_KEY`: khóa quản trị backend, bắt buộc trong Compose; không đưa lên frontend/Git.
- `JELLYDUB_ALLOWED_ORIGINS`: các origin frontend được phép, phân cách bằng dấu phẩy.
- `JELLYDUB_TRUSTED_PROXIES`: CIDR proxy thật để lấy đúng IP khách cho quota; mặc định rỗng.
- `JELLYDUB_MAX_ACTIVE_JOBS`: số job chờ/chạy tối đa, mặc định 5; một worker xử lý lần lượt.
- `JELLYDUB_PUBLIC_UPLOAD_BYTES`: mặc định 524288000 (500 MiB); proxy cần cho upload tương ứng.
- `JELLYDUB_PUBLIC_VIDEO_SECONDS`, `JELLYDUB_PUBLIC_RUNTIME_SECONDS`, `JELLYDUB_PUBLIC_ATTEMPTS_PER_HOUR`: mặc định 0, nghĩa là không giới hạn.
- `JELLYDUB_PUBLIC_ACTIVE_PER_SESSION`: mặc định 1.
- `JELLYDUB_PUBLIC_RETENTION_HOURS`: mặc định 24.
- `JELLYDUB_PUBLIC_DOWNLOAD_SECONDS`: mặc định 900.

Frontend build bằng `node web/build.mjs`, mặc định dùng backend đang phục vụ website. Đặt `JELLYDUB_API_URL` thành URL HTTPS backend mới khi chuyển server rồi redeploy frontend. File build không chứa API key. Localhost dùng backend phục vụ luôn giao diện.

## Provider

Trang `/admin` dùng `JELLYDUB_API_KEY`, không dùng token phiên public. Cấu hình mới áp dụng cho job mới/thử lại; job đã xếp hàng hoặc đang chạy giữ snapshot cấu hình đã nhận. GPU policy nằm ở backend, không thể tắt qua trang quản trị.

Người dùng chọn **VieNeu** hoặc **VoxCPM2** tại **Bộ tạo giọng** trên trang tạo video; lựa chọn được lưu riêng cho từng job. Trang quản trị cấu hình model/runtime cho cả hai, không quyết định thay người dùng. VieNeu dùng giọng đặt sẵn; VoxCPM2 dùng mô tả giọng, không nhận giọng đặt sẵn. Sau khi quản trị cập nhật cấu hình, tải lại trang tạo video để lấy danh sách backend sẵn sàng. VoxCPM2 cần thư mục chứa đúng một `VoxCPM2-BaseLM-*.gguf` và một `VoxCPM2-Acoustic-*.gguf`, cùng `voxcpm2-cli` và thư viện native đã build tương thích GPU/hệ điều hành container. Intel cần bản đã áp dụng `patches/voxcpm2-opencl-audio.patch`; NVIDIA dùng CUDA, AMD dùng HIP/ROCm (chưa kiểm chứng phần cứng NVIDIA/AMD cho VoxCPM2). Engine từ chối kết quả nếu log không xác nhận toàn bộ lớp và acoustic chạy đúng GPU.

Docker có thể ghép thêm `-f docker-compose.voxcpm2.yml` sau file Compose GPU. Đặt `VOXCPM2_RUNTIME_DIR` thành thư mục có `bin/voxcpm2-cli` và các thư viện `.so` đi kèm; `VOXCPM2_MODEL_DIR` trỏ tới thư mục GGUF thực (không dùng symlink trỏ ra ngoài mount). Hai thư mục mount chỉ đọc; UID 10001 cần quyền đọc model và chạy binary. Trong quản trị, đặt thư mục model VoxCPM2 (`voxcpm2_model`) là `/var/lib/jellydub/voxcpm2-models`, binary `/opt/voxcpm2/bin/voxcpm2-cli`, thiết bị GPU phù hợp. Không có binary/model VoxCPM2 trong image mặc định. Model VieNeu (`tts_model`) để trống sẽ dùng mặc định. Bộ chọn public chỉ hiển thị VoxCPM2 khi model/binary hợp lệ; không nhận model hoặc đường dẫn từ người dùng.

Agent API cần tương thích OpenAI chat/completions: `POST <base URL>/chat/completions`, Bearer key, `messages`, `response_format: {"type":"json_object"}`; nội dung `choices[0].message.content` là JSON `{"lines":[...]}`. Chỉ dùng HTTPS, trừ HTTP localhost để kiểm thử. Chưa xác nhận giao thức API công ty khi chưa có tài liệu. Mẫu ở `examples/web-agent-api.toml`.

## Dữ liệu

Volume `backend-data` giữ `/var/lib/jellydub`: upload/job/kết quả, `session-secret`, `usage.sqlite3`, `provider-settings.json` và model/cache. Giữ volume qua redeploy; không dùng nhiều replica chung volume. Đợi job xong trước khi deploy nếu cần tránh gián đoạn.

Khóa provider lưu trong `provider-settings.json` với quyền 0600 trên Linux; không đưa vào request job hoặc frontend. Giữ bí mật bản backup. Cấu hình lưu cũ chọn CPU sẽ bị từ chối khi chạy profile bắt buộc GPU.

Phiên public lưu ở trình duyệt, chưa phải tài khoản đăng nhập. Kết quả hết hạn sau thời gian retention; model/cache dùng chung không tự hết hạn. Log Docker xoay vòng 3 file × 10 MB. Hạ tầng cần giám sát lỗi/dung lượng và backup volume ra ngoài host; Compose chưa tự thực hiện các việc này. Container unhealthy không đồng nghĩa Docker tự restart nếu tiến trình vẫn chạy.

Trước khi đưa vào sử dụng: kiểm tra GPU/encoder thực tế, upload/tải qua HTTPS, cách ly hai phiên, giữ dữ liệu sau restart và nghe/xem một video hoàn chỉnh trên server đích.
