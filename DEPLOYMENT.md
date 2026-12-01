# JellyDub: localhost và Vercel Free

Một backend Python chạy engine, một giao diện trong `web/`.
Các lệnh dưới đây dành cho người triển khai. Người dùng chỉ mở giao diện, chọn video và tải kết quả.

## Localhost

Máy chạy engine cần Python 3.11–3.13, uv và FFmpeg. Trong thư mục source, cài một lần:

```bash
uv sync --locked --no-dev --extra translate --extra asr --extra vieneu
```

Mở ứng dụng:

```bash
uv run --no-sync jellydub web --open
```

Trình duyệt mở `http://127.0.0.1:8770`. Backend phục vụ cả giao diện và API;
không cần Node, build frontend hoặc cấu hình URL khi chạy local.

Chọn video → **Tạo giọng Việt** → theo dõi → **Lưu video**.
Model tự tải khi cần ở lần xử lý đầu. Có lịch sử, hủy và thử lại; không có bước cài desktop riêng.
Đóng tab không dừng backend. Ctrl+C trong cửa sổ backend để dừng ứng dụng.

## Vercel Free

Deploy frontend lên Vercel; engine vẫn chạy ở backend riêng có HTTPS.

Backend hiện tại đã chạy tại `https://desktop-6lhrq47.tailebdbc2.ts.net:8443` và cho phép
website `https://jellyengine.vercel.app`. Source `web/build.mjs` đã đặt sẵn endpoint này:
upload lại thư mục `web` và deploy là frontend nhận URL mới, không bắt buộc thêm biến môi trường.
Mã truy cập riêng nằm trong `runtime/backend/access-code.txt`; không upload thư mục runtime.
Backend chạy trên máy Windows/WSL hiện tại, cần giữ máy bật và có mạng.

1. Import repo vào Vercel, dùng gói Free và đặt **Root Directory** là `web`.
2. Có thể đặt **`JELLYDUB_API_URL`** để dùng backend khác; nếu không đặt thì dùng endpoint đã gắn sẵn.
3. Deploy. `web/vercel.json` đã đặt build command và thư mục đầu ra; không cài npm package.

Build chỉ xuất HTML/CSS/JS và favicon. URL có cấu hình phải dùng HTTPS và không chứa
mật khẩu/query. Không nhúng mã truy cập vào frontend.
Không cần sửa `config.js` thủ công. Build/output sử dụng cấu hình chuẩn của
[Vercel](https://vercel.com/docs/project-configuration/vercel-json).

Ở backend, đặt hai biến môi trường trước khi khởi động:

- `JELLYDUB_API_KEY`: mã truy cập mạnh, cung cấp riêng cho người dùng.
- `JELLYDUB_ALLOWED_ORIGINS`: origin website Vercel, ví dụ `https://TEN-WEBSITE.vercel.app`.

Sau đó chạy backend sau HTTPS reverse proxy:

```bash
uv run --no-sync jellydub web --host 0.0.0.0 --port 8770
```

Người dùng mở website và nhập mã truy cập được cấp; URL backend đã được cấu hình sẵn.
Đây là workspace dùng chung cho người có mã truy cập, chưa có tài khoản/phân quyền từng người.
Vercel Free chỉ phục vụ frontend, không cung cấp tài nguyên xử lý video của backend.

## Dữ liệu

Video và kết quả nằm trong thư mục data của backend; có thể đổi bằng `--data-dir`.
Mặc định nhận file tối đa 2 GB, chạy từng job và giữ kết quả 7 ngày.
Đổi giới hạn bằng `--max-upload-mb` và `--retention-hours`.
Reverse proxy cần cho phép upload tương ứng (2 GB mặc định).
Khi báo cáo yêu cầu xem lại, kiểm tra bản dịch/phụ đề trước khi chia sẻ.

## Kiểm tra

```bash
uv run --group dev pytest -q
node --check web/app.js
```

Khi có backend, đặt `JELLYDUB_API_URL` trong Vercel rồi redeploy để bật xử lý video.
Chưa deploy online trong phiên này. Source đóng gói Windows/Docker cũ được lưu ở
`artifacts/web-simple-2026-11-30/previous/`, không thuộc luồng chính.
