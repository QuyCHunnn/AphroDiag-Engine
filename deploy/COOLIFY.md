# Backend AphroDiag trên Coolify

Frontend tiếp tục ở Vercel. Coolify chạy backend Python/FFmpeg tại cổng nội bộ
8770 và cấp HTTPS qua proxy. Dùng Docker Compose từ Git, theo
[tài liệu Coolify](https://coolify.io/docs/applications/builds/docker-compose).

## Triển khai

1. Đưa các file triển khai lên repo `QuyCHunnn/AphroDiag-Engine`, branch
   `enhance/pipeline-performance`.
2. Trong Coolify, tạo Application từ repo này (GitHub App/deploy key nếu private).
   Chọn branch trên, Build Pack **Docker Compose**, Base Directory `/`,
   Docker Compose Location `/docker-compose.yml`.
3. Trong Environment Variables, đặt `JELLYDUB_API_KEY` thành khóa ngẫu nhiên riêng
   cho quản trị (có thể tạo bằng `openssl rand -hex 32`). Chỉ lưu trong Coolify;
   không đưa lên Git hoặc Vercel. Origin đã mặc định là
   `https://aphrodiag-engine-web.vercel.app`.
4. Gán domain HTTPS cho service `backend`, ví dụ
   `https://api.example.com:8770`. Cổng trong cấu hình domain chỉ cổng container;
   URL người dùng là `https://api.example.com`. Trỏ DNS về server Coolify.
   Compose không publish cổng 8770 ra host.
5. Deploy, xem Build/Runtime Logs và trạng thái healthcheck. Kiểm tra
   `https://api.example.com/api/health` trả `ready: true`.
6. Trên Vercel, đặt `JELLYDUB_API_URL=https://api.example.com` rồi redeploy frontend.
   Mở `/admin`, nhập URL backend mới và khóa quản trị để chọn provider.

Profile `deploy/coolify.toml` dùng Whisper large-v3-turbo qua faster-whisper CPU,
VieNeu CPU, OPUS-MT CPU. Không dùng CLI `agy` hoặc phiên đăng nhập trên máy cá nhân.
Model tải khi xử lý lần đầu; healthcheck chỉ xác nhận dependency/config cơ bản,
không xác nhận model đã tải hoặc video đã xử lý thành công.
Nếu chọn Agent API, cần endpoint/model/key và giao thức tương thích như mô tả
trong `DEPLOYMENT.md`; chưa xác nhận API công ty khi chưa có tài liệu.

Server cần Linux x86_64, dung lượng cho image/dependency/model/video và RAM phù hợp
model large-v3-turbo. Cần đo RAM, dung lượng, tốc độ bằng video thật trên server đích.
Intel GPU hiện tại không tự chuyển theo container: cần host Intel GPU, driver,
quyền thiết bị và image có extra `intel`; cấu hình này chưa bao gồm đường GPU.

Server có GPU nhưng chưa rõ loại: nhờ quản trị chạy `nvidia-smi` và
`lspci | grep -Ei 'vga|3d|display'` trên host rồi cung cấp kết quả.
Chỉ đổi provider/device sau khi đã chọn runtime/driver và kiểm tra trong container;
không chọn Intel GPU chỉ vì máy WSL cũ dùng Intel.

## Dữ liệu và vận hành

Named volume `backend-data` giữ `/var/lib/jellydub`: job/upload/kết quả,
`session-secret`, `usage.sqlite3`, `provider-settings.json`, model và cache.
Giữ nguyên resource/volume khi redeploy. Không chạy `docker compose down -v`.
Volume mới không chứa lịch sử hay cấu hình từ WSL; để chuyển dữ liệu cũ, dừng nhận
job và backend cũ, sao lưu data/model, khôi phục vào volume với owner UID/GID
10001:10001 trước khi chạy backend mới. Giữ bí mật file khóa/settings.

Chạy một replica: hàng đợi nằm trong tiến trình, chưa hỗ trợ nhiều backend dùng
chung volume. Đợi job đang chạy xong trước khi deploy; job có thể bị gián đoạn
khi container dừng. Kiểm tra lịch sử sau restart và dùng thử lại khi cần.

Kết quả mặc định hết hạn sau 24 giờ; model/cache dùng chung không tự hết hạn.
Điều chỉnh `JELLYDUB_PUBLIC_RETENTION_HOURS` theo dung lượng. Log Docker xoay vòng
3 file × 10 MB. `restart: unless-stopped` khởi động lại khi tiến trình thoát;
healthcheck báo unhealthy không tự sửa hoặc restart tiến trình còn sống.
Thiết lập giám sát HTTPS `/api/health`, cảnh báo lỗi/job thất bại và dung lượng ổ
trên host. Sao lưu volume định kỳ ra nơi khác; dừng backend khi sao lưu SQLite
và kiểm tra phục hồi. Chưa có backup ngoài host tự động trong Compose này.

`JELLYDUB_TRUSTED_PROXIES` mặc định rỗng. Sau khi xác định IP/CIDR proxy Coolify,
đặt đúng mạng proxy để quota theo IP khách hoạt động; không dùng `0.0.0.0/0`.
Nếu chưa đặt, backend thấy IP proxy và nhiều người có thể dùng chung quota IP.
Proxy cần xử lý upload ít nhất 100 MiB và không ghi token tải xuống trong log.

## Kiểm tra trước khi chuyển người dùng

- Upload video thật từ Vercel, theo dõi tiến độ, tải và nghe kết quả.
- Kiểm tra hai phiên trình duyệt không xem được job của nhau; khóa admin sai bị từ chối.
- Restart/redeploy rồi kiểm tra lịch sử, cấu hình provider và model/cache còn nguyên.
- Xác nhận HTTPS/domain, quota IP, RAM/CPU/ổ đĩa, cảnh báo và bản sao lưu phục hồi được.
- Tắt backend WSL sau khi endpoint mới đã vượt qua các bước trên.

Kiểm tra Compose cục bộ không khởi động dịch vụ:

```bash
JELLYDUB_API_KEY=validation-only docker compose config --quiet
docker build -t aphrodiag-engine:coolify .
```

Đã kiểm tra local ngày 02/12/2026: Compose hợp lệ; Docker image build thành công;
container chạy UID 10001, API health sẵn sàng, khóa admin sai bị từ chối, tạo phiên
được, token phiên và cấu hình provider còn dùng được sau restart tiến trình backend.
Test suite: 675 passed, 5 deselected. Chưa xử lý video thật trong image này,
chưa kiểm tra GPU hoặc deploy/HTTPS trên server Coolify đích.
