# JellyDub: localhost, Vercel Free và Coolify

Một backend Python chạy engine, một giao diện trong `web/`.
Các lệnh dưới đây dành cho người triển khai. Người dùng chỉ mở giao diện, chọn video và tải kết quả.

Gói GPU có ba file độc lập: `docker-compose.nvidia.yml`,
`docker-compose.intel.yml`, `docker-compose.amd.yml`; mỗi file kế thừa cấu hình
chung trong `docker-compose.yml`. Chọn file theo GPU host, build context là root.
File chung và Docker build mặc định yêu cầu NVIDIA GPU; cấp thiết bị bằng file
theo hãng. `docker-compose.cpu.yml` và Docker target `cpu` giữ bản CPU tường minh cho localhost;
các bản GPU không fallback sang bản này.
Frontend Vercel tiếp tục dùng backend mới qua `JELLYDUB_API_URL`.

Các Docker target `nvidia`, `intel`, `amd` chạy `python -m jellydub.gpu` với
`deploy/gpu.toml`: probe phép tính GPU thật, chọn backend tương ứng và thử encode
H.264 trước khi mở API. `python -m jellydub.gpu --check` chỉ kiểm tra runtime/encoder,
không tải hoặc nghiệm thu model. NVIDIA dùng faster-whisper + PyTorch CUDA + NVENC;
Intel dùng OpenVINO ASR/OPUS/graph TTS và codec + VAAPI;
AMD dùng Whisper/VieNeu/OPUS PyTorch ROCm + VAAPI. Chỉ GPU/driver được runtime tương
ứng hỗ trợ mới chạy được. Không hỗ trợ mọi card hoặc mọi hệ điều hành.

Host NVIDIA cần NVIDIA Container Toolkit và quyền `compute,utility,video`.
Intel/AMD cần `/dev/dri`; AMD cần thêm `/dev/kfd`. Đặt `GPU_RENDER_GID`,
`GPU_VIDEO_GID` theo nhóm thiết bị host; chọn render node qua `JELLYDUB_VAAPI_DEVICE`
(mặc định `/dev/dri/renderD128`). Driver OpenCL/VAAPI trong image phải hỗ trợ GPU host.
Image AMD dùng ROCm 7.2, NVIDIA dùng CUDA 12.6; model/driver cần đủ VRAM.
GPU image đã thay Torch wheel theo hãng; lệnh khởi động dùng Python trực tiếp,
không chạy `uv sync` để tránh cài lại wheel CPU từ cấu hình phát triển.

`gpu_required=true` từ chối CPU, model TTS/API TTS khác VieNeu và voice cloning
chưa xác minh GPU. Trang quản trị không được bỏ chính sách này; cấu hình lưu cũ
chọn CPU sẽ báo lỗi khi chạy bản GPU. OPUS export lần đầu dùng CPU để chuyển đổi
model rồi chạy inference OpenVINO GPU; có thể chọn dịch qua API thay OPUS.
CPU vẫn xử lý I/O, FFmpeg decode/filter phụ đề/audio, VAD, phoneme, sampling và
output heads NumPy của VieNeu Intel. Đây là tăng tốc model/encoder bằng GPU với
kiểm tra thiết bị, không phải chương trình không sử dụng CPU. MKV copy video;
MP4 mới encode NVENC/VAAPI. Không có GPU/encoder phù hợp thì container báo lỗi.
Card compute không có encoder H.264 có thể dùng `mp4=false` để chỉ xuất MKV copy.
Giữ volume `backend-data` và khóa `JELLYDUB_API_KEY` qua các lần redeploy.
Log container xoay vòng; cần giám sát và backup volume trên hạ tầng đích.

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

Chọn video → chọn **Nam/Nữ** và tên giọng → chọn **Lồng tiếng** hoặc **Voice-over** → **Tạo giọng Việt** → theo dõi → **Lưu video**.
Lồng tiếng chỉ giữ giọng Việt; voice-over giữ tiếng gốc ở mức nhỏ. Không tự tách riêng nhạc và giọng gốc.
Model tự tải khi cần ở lần xử lý đầu. Có lịch sử, hủy và thử lại; không có bước cài desktop riêng.
Đóng tab không dừng backend. Ctrl+C trong cửa sổ backend để dừng ứng dụng.

Chỉ dẫn cảm xúc/cách đọc được tạo bên trong engine, dùng chung cho `auto`, `dub`, `preview` và backend web. Mặc định dùng quy tắc local, không gọi API. Có thể chạy `jellydub web --config examples/speech-direction.toml` và chỉnh cấu hình mẫu để bật Gemini phân tích lời thoại cùng ngữ cảnh. Chế độ này cần khóa API và có thể phát sinh phí; không tự bật chỉ vì máy có khóa. Engine lưu `speech-direction.json` trong cache công việc, đồng thời đưa vào báo cáo kiểm tra của luồng `auto`. Báo cáo phân biệt chỉ dẫn gửi tới TTS, mô phỏng bằng dấu câu và không hỗ trợ; chưa xác nhận cảm xúc nghe được. Các luồng live/HLS cũ chưa tích hợp bước phân tích này.

## Intel GPU trên máy chạy backend

Cài thêm `--extra intel` khi đồng bộ môi trường, rồi chạy:

```bash
uv run --no-sync jellydub web --config examples/web-intel.toml
```

Cấu hình này dùng OpenVINO GPU cho nhận dạng tiếng Anh. VieNeu v3 Turbo và OPUS
vẫn dùng CPU trên Intel; đây chưa phải pipeline chạy toàn bộ bằng GPU.
Thiết bị/model của phiên public lấy từ cấu hình host, người dùng web không đổi được.
Yêu cầu GPU tường minh sẽ báo lỗi nếu không chạy được, không âm thầm đổi sang CPU.
Đo tốc độ trên máy đích trước khi dùng; Intel iGPU không luôn nhanh hơn CPU.

## Dịch theo ngữ cảnh trên backend

Backend public dùng bộ dịch do người vận hành chọn trong TOML. Trình duyệt không
được đổi provider/model. Mẫu `examples/web-contextual.toml` dùng CLI `agy` đã cài
và đăng nhập bằng tài khoản của người vận hành; kiểm tra model bằng `agy models`
trước khi chọn `translator_model`. Tài khoản chạy service cần truy cập được CLI
trong PATH và có phiên đăng nhập riêng phù hợp.

```bash
uv run --no-sync jellydub web --config examples/web-contextual.toml
```

Chế độ này dịch online qua CLI, phụ thuộc kết nối và quota tài khoản; không dùng
khóa API trong frontend. CLI chỉ được trả kết quả dịch, bị chặn đọc file/chạy tool.
Prompt dùng ngữ cảnh hội thoại, giữ tên riêng, dịch thuật ngữ theo chủ đề và yêu cầu
lời Việt ngắn theo thời lượng. Bản dịch cache được kiểm tra theo nguồn, provider,
model và phiên bản prompt. Nếu bộ dịch lỗi, job báo lỗi để thử lại, không tự đổi về
OPUS. Đây chưa phải cam kết nhận dạng hoặc dịch đúng mọi tên riêng/thuật ngữ.

## Trang quản trị provider

Mở `/admin` trên frontend Vercel hoặc `http://127.0.0.1:8770/admin` khi chạy local.
Nhập URL backend và mã quản trị **JELLYDUB_API_KEY của backend**. Trang quản trị
không dùng token phiên public; người upload video vẫn không cần đăng nhập.
Nếu chạy local chưa đặt `JELLYDUB_API_KEY`, cần đặt biến này rồi khởi động lại backend
để bật API quản trị. Không đặt mã quản trị trong `web/config.js` hoặc biến frontend Vercel.

Trang này cho phép cấu hình ASR (backend, model, thiết bị, beam size, từ vựng gợi ý),
provider dịch/model/API base URL, provider TTS/model/thiết bị, khóa Gemini và Agent API.
**Lưu cấu hình** áp dụng cho video mới; lượt thử lại dùng cấu hình mới. Job đã xếp hàng
hoặc đang chạy giữ cấu hình và khóa đã nhận khi tạo job. Model ASR/URL bị đổi sẽ dùng
cache khác. Chọn GPU tường minh không có fallback CPU tự động.

Với Agent API chọn **OpenAI-compatible**, nhập model và API base URL, ví dụ URL kết thúc
bằng `/v1` nếu provider yêu cầu. Adapter gửi `POST <base URL>/chat/completions`, Bearer API
key, `messages` và `response_format: {"type":"json_object"}`; response cần
`choices[0].message.content` chứa JSON `{"lines":[...]}`. Chỉ hỗ trợ HTTPS, ngoại trừ HTTP
localhost để kiểm thử. Không đi theo redirect mang khóa sang endpoint khác.
API công ty chưa có tài liệu nên chưa xác nhận tương thích; giao thức khác cần adapter riêng.

Khóa nhập mới lưu trong `<data-dir>/provider-settings.json` với quyền 0600 trên Linux,
được truyền qua môi trường riêng của worker; không đưa vào request job, log hoặc Git.
Máy Windows cần giới hạn ACL thư mục data cho tài khoản chạy backend. Mã quản trị chỉ giữ
trong bộ nhớ tab. Để trống ô khóa để giữ khóa cũ; chọn **Xóa khóa** để bỏ khóa, kể cả khóa
Gemini được thừa kế từ biến môi trường. File settings được ưu tiên hơn TOML cho các trường
đã lưu. Xóa file này khi backend đã dừng để quay về cấu hình TOML/biến môi trường.

**Thử bộ dịch đã lưu** gửi một câu mẫu thật qua adapter đang dùng; thao tác có thể dùng quota
provider. OPUS-MT chạy local nên kiểm tra bằng một video thay vì phép thử API. Phép thử
provider không chứng nhận ASR/TTS hay chất lượng bản dịch cả video.

### ASR chất lượng cao trên Intel

Có thể chọn `OpenVINO`, `Intel GPU`, model `large-v3-turbo`. Backend tải model
`OpenVINO/whisper-large-v3-turbo-int8-ov` khi cần. Cần cài extra `intel`, driver Intel/WSL
và đủ RAM; model lớn chậm hơn `small` trên một số máy. Báo cáo job ghi thiết bị thực thi
encoder/decoder. Từ vựng gợi ý chỉ giúp nhận dạng tên riêng/thuật ngữ đã biết; không phải
quy tắc tự sửa tên. Cần đối chiếu lời thoại nghe không rõ trước khi dùng kết quả chính thức.

## Vercel Free

Deploy frontend lên Vercel; engine vẫn chạy ở backend riêng có HTTPS.

Backend hiện tại đã chạy tại `https://desktop-6lhrq47.tailebdbc2.ts.net:8443` và cho phép
website `https://aphrodiag-engine-web.vercel.app`. Source `web/build.mjs` đã đặt sẵn endpoint này:
upload lại thư mục `web` và deploy là frontend nhận URL mới, không bắt buộc thêm biến môi trường.
Không upload thư mục runtime hoặc thông tin quản trị lên Git/Vercel.
Backend chạy trên máy Windows/WSL hiện tại, cần giữ máy bật và có mạng.

1. Import repo vào Vercel, dùng gói Free và đặt **Root Directory** là `web`.
2. Có thể đặt **`JELLYDUB_API_URL`** để dùng backend khác; nếu không đặt thì dùng endpoint đã gắn sẵn.
3. Deploy. `web/vercel.json` đã đặt build command và thư mục đầu ra; không cài npm package.

Build chỉ xuất HTML/CSS/JS và favicon. URL có cấu hình phải dùng HTTPS và không chứa
mật khẩu/query. Không nhúng mã truy cập vào frontend.
Không cần sửa `config.js` thủ công. Build/output sử dụng cấu hình chuẩn của
[Vercel](https://vercel.com/docs/project-configuration/vercel-json).

Ở backend, đặt biến môi trường trước khi khởi động:

- `JELLYDUB_ALLOWED_ORIGINS`: origin website Vercel, ví dụ `https://TEN-WEBSITE.vercel.app`.
- `JELLYDUB_TRUSTED_PROXIES`: CIDR của reverse proxy thực sự, ví dụ `127.0.0.1/32,::1/128` nếu proxy cùng máy. Proxy phải ghi đè `X-Forwarded-For` bằng IP khách; không tin header do khách tự gửi.
- `JELLYDUB_API_KEY`: tùy chọn, khóa quản trị riêng có thể đọc mọi công việc. Không cung cấp cho người dùng, không nhúng frontend. Đổi khóa nếu từng dùng làm mã truy cập chung.

Sau đó chạy backend sau HTTPS reverse proxy:

```bash
uv run --no-sync jellydub web --public --host 127.0.0.1 --port 8770
```

Người dùng mở website; phiên ẩn danh được tạo tự động, không nhập mã. Mỗi phiên có lịch sử riêng, được lưu trong trình duyệt. Xóa dữ liệu trình duyệt hoặc dùng trình duyệt khác sẽ không lấy lại lịch sử cũ; đây chưa phải tài khoản đăng nhập.
Vercel Free chỉ phục vụ frontend, không cung cấp tài nguyên xử lý video của backend.

Mẫu cấu hình Linux nằm trong `deploy/`: service systemd, biến môi trường và đoạn cấu hình Nginx cho HTTPS. Cần điều chỉnh đường dẫn, tạo tài khoản dịch vụ/thư mục và cấu hình chứng chỉ trên host thật. Các mẫu này chưa được nghiệm thu trên VPS mới. Chưa có VPS thì dùng máy hiện tại để thử; website chưa thể hoạt động độc lập khi máy này tắt.

## Dữ liệu

Video và kết quả nằm trong thư mục data của backend; có thể đổi bằng `--data-dir`.
Chế độ public mặc định nhận file tối đa 100 MB, không giới hạn thời lượng video; mỗi phiên có một công việc đang chờ/chạy và không giới hạn lượt tạo hoặc thử lại theo giờ. Một worker xử lý lần lượt; không tự dừng theo thời gian xử lý. Phiên mới cũng bị giới hạn theo IP. Đây là giới hạn sử dụng, không thay thế bảo vệ lưu lượng của host.
Kết quả public được giữ 24 giờ. Link tải có chữ ký hết hạn sau 15 phút; mở lại công việc để nhận link mới. Người nhận link hợp lệ có thể tải trong thời hạn đó. Cache xử lý nằm cùng công việc và được xóa khi công việc hết hạn; model dùng chung được giữ lại.
Giá trị `0` của `JELLYDUB_PUBLIC_VIDEO_SECONDS`, `JELLYDUB_PUBLIC_RUNTIME_SECONDS` và `JELLYDUB_PUBLIC_ATTEMPTS_PER_HOUR` nghĩa là không giới hạn. Các biến `JELLYDUB_PUBLIC_*` trong `deploy/backend.env.example` điều chỉnh giới hạn public. Reverse proxy cần cho upload tương ứng. Giữ bền vững thư mục data, bao gồm `session-secret` và `usage.sqlite3`, qua các lần restart/deploy để không mất phiên hoặc reset quota.
Khi báo cáo yêu cầu xem lại, kiểm tra bản dịch/phụ đề trước khi chia sẻ.

## Kiểm tra

```bash
uv run --group dev pytest -q
node --check web/app.js
```

Khi có backend, đặt `JELLYDUB_API_URL` trong Vercel rồi redeploy để bật xử lý video.
Nghiệm thu bản public cần kiểm tra hai phiên không đọc được công việc của nhau, chọn giọng/chế độ được giữ tới kết quả, upload và tải thật qua HTTPS, xem lại lịch sử sau reload, và nghe kiểm tra chất lượng. Điều kiện chạy liên tục khi máy cá nhân tắt còn phụ thuộc host backend public; Vercel frontend không đáp ứng điều kiện này một mình.
Source đóng gói Windows/Docker cũ được lưu ở
`artifacts/web-simple-2026-11-30/previous/`, không thuộc luồng chính.
