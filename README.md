# JellyDub Engine

**Đưa video tiếng Anh vào, nhận video có giọng đọc và phụ đề tiếng Việt.**

JellyDub tự chép lời từ video, dịch sang tiếng Việt, tạo giọng rồi xuất video. Không cần SRT, file chỉ dẫn, giọng tham chiếu hoặc bước nghe thử. Video gốc được giữ nguyên.

Dùng được bằng **giao diện web kéo-thả video** hoặc CLI. Mặc định dùng **VieNeu**, chạy cục bộ và không cần API key. Hai cách triển khai chính: localhost và frontend Vercel Free, cùng dùng backend Python. Xem [hướng dẫn triển khai](DEPLOYMENT.md).

## 1. Cài đặt một lần

Các lệnh cài/chạy dành cho người triển khai; người dùng thao tác trên trình duyệt.
Máy chạy engine cần **Python 3.11–3.13**, **FFmpeg** và **uv**.
Trong thư mục source:

```bash
uv sync --locked --no-dev --extra translate --extra asr --extra vieneu
```

## 2. Dùng giao diện web

```bash
uv run --no-sync jellydub web --open
```

Mở `http://127.0.0.1:8770`, kéo-thả video và bấm **Tạo giọng Việt**. Giao diện hiển thị tiến độ, nhật ký, nút hủy và các file tải xuống. Không cần nhập lệnh cho từng video.

Chọn **Nam/Nữ**, tên giọng, rồi chọn **Lồng tiếng** (chỉ giọng Việt) hoặc **Voice-over** (giữ tiếng gốc nhỏ). Phiên trình duyệt được tạo tự động, không cần mã truy cập; giữ cùng trình duyệt để xem lại lịch sử.

Engine tự tạo chỉ dẫn cách đọc trước TTS; web không cần nhập emotion. Mặc định `speech_direction = "local"` chỉ dùng dấu câu và chỉ dẫn sân khấu rõ ràng trong phụ đề, chưa phân tích cảm xúc từ âm thanh. Muốn AI phân tích ngữ cảnh từng câu, chọn `"gemini"` trong cấu hình engine và cấp `GEMINI_API_KEY` (có thể phát sinh phí API); xem [cấu hình mẫu](examples/speech-direction.toml). VieNeu không nhận trực tiếp emotion/nhấn giọng; engine ghi phần không hỗ trợ trong báo cáo, không tự đổi nhà cung cấp. Gemini/VoxCPM2 nhận chỉ dẫn nhưng vẫn cần nghe kiểm tra. Phụ đề và thời gian gốc được giữ nguyên.

Backend phục vụ luôn giao diện khi chạy localhost. Khi dùng Vercel Free, deploy thư mục `web` và cấu hình sẵn URL backend. Xem [DEPLOYMENT.md](DEPLOYMENT.md).

## 3. Chạy video bằng CLI

Đặt video tiếng Anh vào thư mục repo rồi chạy:

```bash
uv run --no-sync jellydub auto "video.mp4" --out-dir output
```

Thay `video.mp4` bằng đường dẫn video của bạn. Engine nhận dạng ngôn ngữ và dừng nếu kết quả không phải tiếng Anh. Nhận dạng có thể sai với video ít lời hoặc nhiều ngôn ngữ.

Quy trình chạy lần lượt: chép lời → dịch → tạo giọng → xuất video → kiểm tra file. Không tìm hoặc tải phụ đề có sẵn, không dừng để nghe thử. Tạo giọng từng câu một theo mặc định để giảm tải máy; thời gian chạy tùy độ dài video và phần cứng.

## 4. Nhận kết quả

Mở thư mục `output` sau khi lệnh hoàn tất:

- `video.AI-Dub.vi.mkv`: video có giọng đọc và phụ đề tiếng Việt, mở bằng VLC.
- `video.vi.srt`: phụ đề tiếng Việt rời.

Track **Tiếng Việt (AI Dub)** chỉ có giọng mới, không giữ nhạc nền/hiệu ứng hoặc trộn tiếng Anh. MKV vẫn giữ các track gốc riêng; chọn track Việt trong VLC nếu trình phát chưa chọn sẵn.

Engine tự kiểm tra stream âm thanh, phụ đề và thời lượng đầu ra. Kiểm tra này không đánh giá được ý nghĩa bản dịch hoặc độ tự nhiên của giọng.

## Nếu bị gián đoạn

Chạy lại đúng lệnh trên. Engine tái sử dụng các bước và câu đã có cache hợp lệ; câu TTS bị lỗi được thử lại một lần trong mỗi lượt chạy. Không cần bắt đầu lại toàn bộ. Giữ thư mục cache mặc định `~/.cache/jellydub` để dùng cơ chế này.

Nếu báo thiếu thành phần, chạy:

```bash
uv run --no-sync jellydub doctor
```

Lần đầu cần mạng để tải thư viện/model. Các lần sau có thể dùng lại model đã tải.

## Khi cần thêm

Xem tùy chọn CLI bằng `uv run --no-sync jellydub --help` hoặc `uv run --no-sync jellydub auto --help`.

Các lệnh kỹ thuật `translate`, `dub`, `preview` dành cho xử lý riêng; không thuộc quy trình `auto`. `auto` không nhận `--srt`, `--source-lang`, `--mix` hoặc `--pipeline-mode`.

Cấu hình đầy đủ ở [jellydub.example.toml](jellydub.example.toml). Gemini dùng [jellydub.gemini.toml](jellydub.gemini.toml); VoxCPM2 dùng [jellydub.voxcpm2.example.toml](jellydub.voxcpm2.example.toml) sau khi chuẩn bị runtime/model. HLS còn thử nghiệm; Live/HLS chưa có xác thực.

Phát triển: `uv sync --group dev`, sau đó `uv run pytest -q`.

**Giấy phép:** mã nguồn MIT; thư viện, model và dịch vụ có điều khoản riêng. Xem [ghi chú bên thứ ba](LICENSES-THIRD-PARTY.md).
