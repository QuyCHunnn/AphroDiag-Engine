"use strict";
const $ = (id) => document.getElementById(id);
const form = $("settings-form");
let token = "";
let endpoint = "";
let dirty = false;
let busy = false;
try { $("engine-url").value = localStorage.getItem("jellydubAdminUrl") || window.JELLYDUB_CONFIG?.apiUrl || location.origin; }
catch { $("engine-url").value = window.JELLYDUB_CONFIG?.apiUrl || location.origin; }
function feedback(message, error = false) {
  $("feedback").textContent = message;
  $("feedback").dataset.error = String(error);
  $("feedback").hidden = false;
}
function setBusy(value) {
  busy = value;
  for (const element of document.querySelectorAll("button")) element.disabled = value;
}
function setDirty(value) {
  dirty = value;
  $("save-state").textContent = value ? "Có thay đổi chưa lưu." : "Cấu hình đã lưu. Video đang chạy giữ cấu hình cũ.";
}
function providerFields() {
  $("tts-model-help").textContent = "Để trống để dùng model VieNeu mặc định.";
  const provider = form.elements.translator.value;
  $("agent-fields").hidden = provider !== "openai-compatible";
  $("provider-url").required = provider === "openai-compatible";
  $("translator-model").required = provider === "openai-compatible";
  $("model-help").textContent = provider === "openai-compatible" ? "Nhập đúng model ID được cấp bởi provider." : "Để trống sẽ dùng model mặc định của engine.";
}
function render(data) {
  for (const [key, value] of Object.entries(data.settings)) {
    if (form.elements[key]) form.elements[key].value = value ?? "";
  }
  for (const name of ["agent", "gemini"]) {
    $(name + "-key").value = "";
    $("clear-" + name + "-key").checked = false;
    $(name + "-key-status").textContent = data.credentials[name + "_api_key"] ? "Đã có khóa tại backend. Để trống để giữ nguyên." : "Chưa cấu hình khóa.";
  }
  providerFields();
  setDirty(false);
}
async function api(path, body) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), path.endsWith("/test") ? 190000 : 15000);
  try {
    const response = await fetch(endpoint + path, {
      method: body === undefined ? "GET" : "POST",
      headers: { Authorization: "Bearer " + token, ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : JSON.stringify(body), signal: controller.signal, cache: "no-store",
    });
    const data = await response.json();
    if (!response.ok) {
      if (response.status === 401) logout();
      throw new Error(data.error || "Yêu cầu thất bại.");
    }
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("Hết thời gian chờ backend. Kiểm tra lại kết nối.");
    if (error instanceof TypeError) throw new Error("Không kết nối được backend. Kiểm tra địa chỉ, dịch vụ và CORS.");
    throw error;
  } finally { clearTimeout(timeout); }
}
function logout() {
  token = "";
  $("operator-token").value = "";
  $("operator-token").disabled = false;
  $("engine-url").disabled = false;
  form.reset();
  form.hidden = true;
  $("disconnect").hidden = true;
  $("connect").hidden = false;
  $("connection-state").textContent = "Chưa kết nối";
  setDirty(false);
}
$("connect-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  let url;
  try {
    url = new URL($("engine-url").value.trim());
    if (url.username || url.password || url.search || url.hash || (url.protocol !== "https:" && !(url.protocol === "http:" && ["localhost", "127.0.0.1", "[::1]"].includes(url.hostname)))) throw new Error();
  } catch { feedback("Dùng URL HTTPS hợp lệ, không chứa thông tin đăng nhập. HTTP chỉ dùng với localhost.", true); return; }
  endpoint = url.href.replace(/\/$/, "");
  token = $("operator-token").value.trim();
  setBusy(true);
  try {
    const data = await api("/api/admin/providers");
    render(data);
    form.hidden = false;
    $("disconnect").hidden = false;
    $("connect").hidden = true;
    $("operator-token").value = "";
    $("operator-token").disabled = true;
    $("engine-url").disabled = true;
    $("connection-state").textContent = "Đã kết nối quản trị";
    try { localStorage.setItem("jellydubAdminUrl", endpoint); } catch { /* Storage is optional. */ }
    feedback("Đã tải cấu hình từ backend.");
  } catch (error) { token = ""; feedback(error.message, true); }
  finally { setBusy(false); }
});
$("disconnect").addEventListener("click", () => { logout(); feedback("Đã đăng xuất. Mã quản trị đã được xóa khỏi bộ nhớ tab."); });
form.addEventListener("input", () => { setDirty(true); providerFields(); });
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy) return;
  const settings = Object.fromEntries(new FormData(form));
  settings.asr_beam_size = Number(settings.asr_beam_size);
  settings.voxcpm2_timeout = Number(settings.voxcpm2_timeout);
  for (const key of ["translator_model", "translator_base_url", "tts_model", "voxcpm2_binary", "voxcpm2_model"]) settings[key] = settings[key].trim() || null;
  if (settings.translator !== "openai-compatible") settings.translator_base_url = null;
  const credentials = {};
  for (const name of ["agent", "gemini"]) {
    if ($("clear-" + name + "-key").checked) credentials[name + "_api_key"] = null;
    else if ($(name + "-key").value.trim()) credentials[name + "_api_key"] = $(name + "-key").value.trim();
  }
  setBusy(true);
  feedback("Đang lưu cấu hình…");
  try { render(await api("/api/admin/providers", { settings, credentials })); feedback("Đã lưu. Cấu hình áp dụng cho video mới và lượt thử lại."); }
  catch (error) { feedback(error.message, true); }
  finally { setBusy(false); }
});
$("test-provider").addEventListener("click", async () => {
  if (busy) return;
  if (dirty) { feedback("Lưu các thay đổi trước khi thử bộ dịch.", true); return; }
  setBusy(true);
  feedback("Đang gửi câu mẫu tới bộ dịch đã lưu…");
  try { const data = await api("/api/admin/providers/test", {}); feedback("Kết nối thành công. Câu trả lời: " + data.translation); }
  catch (error) { feedback(error.message, true); }
  finally { setBusy(false); }
});
window.addEventListener("beforeunload", (event) => { if (dirty) { event.preventDefault(); event.returnValue = ""; } });
