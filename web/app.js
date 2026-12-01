(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const configured = window.JELLYDUB_CONFIG || {};
  const state = {
    base: configured.local ? "" : configured.apiUrl || sessionStorage.getItem("jellydub.apiUrl") || "",
    key: configured.local ? "" : sessionStorage.getItem("jellydub.accessCode") || "",
    health: null,
    file: null,
    job: null,
    poll: null,
    polling: false,
    pollToken: 0,
    generation: 0,
    xhr: null,
    logSignature: "",
    history: []
  };

  const statusText = {
    queued: "Đang chờ đến lượt",
    running: "Đang xử lý",
    cancelling: "Đang hủy",
    completed: "Hoàn tất",
    failed: "Xử lý thất bại",
    cancelled: "Đã hủy"
  };

  function apiUrl(path) {
    return state.base.replace(/\/$/, "") + path;
  }

  async function probeBackend(base, key) {
    const headers = new Headers();
    if (key) headers.set("Authorization", `Bearer ${key}`);
    const load = async (path) => {
      const response = await fetch(base.replace(/\/$/, "") + path, { headers, cache: "no-store" });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.error || `Lỗi HTTP ${response.status}`);
      return data;
    };
    const health = await load("/api/health");
    if (health.auth_required) {
      if (!key) throw new Error("Máy chủ yêu cầu mã truy cập.");
      await load("/api/auth");
    }
    return health;
  }

  async function request(path, options = {}) {
    const headers = new Headers(options.headers || {});
    if (state.key) headers.set("Authorization", `Bearer ${state.key}`);
    const response = await fetch(apiUrl(path), { ...options, headers, cache: "no-store" });
    const data = await response.json().catch(() => ({ error: "Máy chủ trả về dữ liệu không hợp lệ" }));
    if (!response.ok) {
      const error = new Error(data.error || `Lỗi HTTP ${response.status}`);
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function showError(element, message) {
    if (element.id === "formError" && state.job && !$("jobCard").classList.contains("hidden")) element = $("jobError");
    element.textContent = message;
    element.classList.toggle("hidden", !message);
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes < 0) return "";
    if (bytes < 1024) return `${Math.round(bytes)} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
    return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  }

  function setConnection(label, mode) {
    $("connection").className = `connection ${mode}`;
    $("connection").querySelector("span").textContent = label;
  }

  function populateOptions() {
    const local = state.health.local === true;
    $("settingsButton").classList.toggle("hidden", local);
    $("apiUrlLabel").classList.toggle("hidden", local || !!configured.apiUrl);
    $("settingsButton").textContent = configured.apiUrl ? "Mã truy cập" : "Kết nối";
    $("privacyText").textContent = local
      ? "Video được xử lý trên máy này."
      : "Video được tải lên và xử lý tại máy chủ JellyDub.";
    const tts = state.health.defaults?.tts || "vieneu";
    $("voice").disabled = tts !== "vieneu";
    $("voiceLabel").classList.toggle("hidden", tts !== "vieneu");
    $("fileLimit").textContent = `Tối đa ${formatBytes(state.health.max_upload_bytes || 2 * 1024 ** 3)}`;
    if (!state.health.ffmpeg) showError($("formError"), "Máy chạy JellyDub chưa có FFmpeg. Liên hệ người triển khai để bổ sung.");
  }

  async function loadHistory() {
    try {
      state.history = (await request("/api/jobs")).jobs;
      $("historyMessage").textContent = state.history.length ? "Chọn video để xem tiến độ hoặc lấy lại kết quả." : "Chưa có video nào.";
      $("historyList").replaceChildren();
      for (const job of state.history) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "history-item";
        const name = document.createElement("strong");
        name.textContent = job.name;
        const detail = document.createElement("span");
        detail.textContent = `${statusText[job.status] || job.status} · ${new Date(job.created_at * 1000).toLocaleString("vi-VN")}`;
        button.append(name, detail);
        button.addEventListener("click", async () => {
          if (state.xhr) return;
          try {
            state.job = (await request(`/api/jobs/${job.id}`)).job;
            sessionStorage.setItem("jellydub.jobId", job.id);
            renderJob();
            startPolling();
          } catch (error) { showError($("formError"), error.message); }
        });
        $("historyList").append(button);
      }
    } catch {
      $("historyMessage").textContent = "Chưa lấy được lịch sử. Mở lại JellyDub để thử lại.";
    }
  }

  async function loadHealth({ quiet = false } = {}) {
    try {
      state.health = await request("/api/health");
      populateOptions();
      setConnection(state.health.auth_required && !state.key ? "Cần mã truy cập" : "Đã kết nối", "online");
      if (!quiet && state.health.ffmpeg) showError($("formError"), "");
      return true;
    } catch (error) {
      setConnection("Chưa kết nối", "offline");
      if (!quiet) {
        showError($("formError"), error.message);
        openSettings(error.message);
      }
      return false;
    }
  }

  function selectFile(file) {
    if (!file) return;
    const extension = `.${file.name.split(".").pop().toLowerCase()}`;
    const allowed = state.health?.extensions || [".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"];
    if (!allowed.includes(extension)) {
      showError($("formError"), "Định dạng video không được hỗ trợ.");
      return;
    }
    if (file.size > (state.health?.max_upload_bytes || 2 * 1024 ** 3)) {
      showError($("formError"), `Video vượt quá giới hạn ${formatBytes(state.health.max_upload_bytes)}.`);
      return;
    }
    state.file = file;
    $("fileName").textContent = file.name;
    $("fileSize").textContent = formatBytes(file.size);
    $("selectedFile").classList.remove("hidden");
    $("dropTitle").textContent = "Đã chọn video";
    $("dropHint").textContent = "Bấm để chọn video khác";
    $("videoInput").value = "";
    showError($("formError"), "");
  }

  function removeFile() {
    state.file = null;
    $("videoInput").value = "";
    $("selectedFile").classList.add("hidden");
    $("dropTitle").textContent = "Kéo-thả video vào đây";
    $("dropHint").textContent = "hoặc bấm để chọn file từ máy";
  }

  function upload(form) {
    if (state.xhr || state.job && ["queued", "running", "cancelling"].includes(state.job.status)) return;
    if (!state.file) {
      showError($("formError"), "Chọn một video trước khi bắt đầu.");
      return;
    }
    showError($("formError"), "");
    const data = new FormData(form);
    data.set("mp4", $("mp4").checked ? "true" : "false");
    data.set("video", state.file, state.file.name);
    const xhr = new XMLHttpRequest();
    state.xhr = xhr;
    xhr.open("POST", apiUrl("/api/jobs"));
    if (state.key) xhr.setRequestHeader("Authorization", `Bearer ${state.key}`);
    xhr.upload.onprogress = (event) => {
      if (!event.lengthComputable) return;
      const percent = Math.round(event.loaded / event.total * 100);
      $("uploadProgress").classList.remove("hidden");
      $("uploadPercent").textContent = `${percent}%`;
      $("uploadBar").value = percent;
    };
    xhr.onload = async () => {
      state.xhr = null;
      $("uploadProgress").classList.add("hidden");
      $("submitButton").disabled = false;
      let payload;
      try { payload = JSON.parse(xhr.responseText); } catch { payload = {}; }
      if (xhr.status < 200 || xhr.status >= 300 || !payload.job) {
        showError($("formError"), payload.error || "Không thể tạo job.");
        return;
      }
      sessionStorage.setItem("jellydub.jobId", payload.job.id);
      state.job = payload.job;
      state.logSignature = "";
      renderJob();
      startPolling();
      loadHistory();
    };
    xhr.onerror = () => {
      state.xhr = null;
      $("uploadProgress").classList.add("hidden");
      $("submitButton").disabled = false;
      showError($("formError"), "Upload bị gián đoạn. Kiểm tra địa chỉ API và kết nối mạng.");
    };
    $("submitButton").disabled = true;
    xhr.send(data);
  }

  function stageIndex(job) {
    if (job.status === "completed") return 4;
    return ({ prepare: -1, queued: -1, transcribe: 0, translate: 1, dub: 2, align: 2, mix: 3, export: 3 })[job.stage] ?? -1;
  }

  function jobMessage(job) {
    if (job.status === "completed" && job.quality_status === "needs_review") return "Video đã tạo. Hãy xem lại bản dịch và phụ đề trước khi chia sẻ.";
    if (job.error) {
      if (/English video|English video only|unsupported language/i.test(job.error)) return "Video chưa được nhận dạng là tiếng Anh. Hãy chọn video tiếng Anh có lời nói rõ.";
      if (/audio track|no speech|any speech/i.test(job.error)) return "Chưa tìm thấy lời nói trong video. Hãy chọn video có âm thanh và lời nói rõ.";
      if (/space|disk|dung lượng/i.test(job.error)) return "Không đủ dung lượng để xử lý. Giải phóng chỗ trống rồi bấm Thử lại video.";
      return "Video chưa xử lý xong. Bấm Thử lại video; nếu vẫn lỗi, lưu nhật ký để gửi hỗ trợ.";
    }
    const messages = {
      queued: "Đang chờ đến lượt xử lý…", prepare: "Đang kiểm tra và chuẩn bị video…",
      transcribe: "Đang chép lời tiếng Anh…", translate: "Đang dịch sang tiếng Việt…",
      dub: "Đang tạo giọng đọc tiếng Việt…", align: "Đang căn giọng đọc theo video…",
      mix: "Đang ghép âm thanh…", export: "Đang xuất video và phụ đề…"
    };
    const count = /(?:Translation|TTS) (\d+)\/(\d+)/.exec(job.message || "");
    return (messages[job.stage] || job.message) + (count ? ` (${count[1]}/${count[2]} đoạn)` : "");
  }

  function renderJob() {
    const job = state.job;
    if (!job) return;
    showError($("jobError"), "");
    $("uploadCard").classList.add("hidden");
    $("jobCard").classList.remove("hidden");
    $("jobName").textContent = job.name;
    $("jobStatus").textContent = statusText[job.status] || job.status;
    $("jobPercent").textContent = `${job.percent}%`;
    $("jobBar").value = job.percent;
    $("jobMessage").textContent = jobMessage(job);
    const active = ["queued", "running", "cancelling"].includes(job.status);
    $("cancelButton").classList.toggle("hidden", !active);
    $("retryButton").classList.toggle("hidden", !["failed", "cancelled"].includes(job.status));
    $("cancelButton").disabled = job.status === "cancelling";
    $("newJobButton").disabled = active;
    $("jobPulse").className = `pulse ${active ? "" : job.status === "failed" ? "failed" : "idle"}`;
    const current = stageIndex(job);
    for (const element of $("stages").children) {
      const index = Number(element.dataset.stage);
      element.classList.toggle("active", active && index === current);
      element.classList.toggle("done", index < current);
    }
    renderLogs([...(job.logs || []), ...(job.error ? [job.error] : [])]);
    renderOutputs(job.outputs || [], job.status === "completed");
  }

  function renderLogs(logs) {
    const signature = logs.join("\n");
    if (state.logSignature === signature && $("logs").children.length) return;
    state.logSignature = signature;
    $("logs").replaceChildren();
    for (const line of logs) {
      const item = document.createElement("li");
      item.textContent = line;
      $("logs").append(item);
    }
    $("logs").scrollTop = $("logs").scrollHeight;
  }

  function renderOutputs(outputs, complete) {
    $("outputsSection").classList.toggle("hidden", !complete || !outputs.length);
    $("outputs").replaceChildren();
    const preferred = outputs.find((output) => output.id === "mp4") || outputs.find((output) => output.id === "mkv");
    for (const output of [...outputs].sort((a, b) => Number(b === preferred) - Number(a === preferred))) {
      const card = document.createElement("article");
      card.className = "output";
      const info = document.createElement("div");
      const label = document.createElement("strong");
      label.textContent = output.label;
      const name = document.createElement("small");
      name.textContent = `${output.name} · ${formatBytes(output.size)}`;
      info.append(label, name);
      const link = document.createElement("a");
      link.href = apiUrl(output.url);
      link.textContent = output === preferred ? "Lưu video" : "Tải xuống";
      if (output === preferred) card.classList.add("main-output");
      link.rel = "noopener";
      card.append(info, link);
      $("outputs").append(card);
    }
  }

  async function pollJob() {
    if (state.polling || !state.job || !["queued", "running", "cancelling"].includes(state.job.status)) return;
    const jobId = state.job.id;
    const generation = state.generation;
    const pollToken = state.pollToken;
    state.polling = true;
    try {
      const payload = await request(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (generation !== state.generation || state.job?.id !== jobId) return;
      const currentTerminal = ["completed", "failed", "cancelled"].includes(state.job.status);
      if (currentTerminal && ["queued", "running", "cancelling"].includes(payload.job.status)) return;
      state.job = payload.job;
      renderJob();
      setConnection(state.health.auth_required && !state.key ? "Cần mã truy cập" : "Đã kết nối", "online");
      if (!["queued", "running", "cancelling"].includes(state.job.status)) {
        clearInterval(state.poll);
        state.poll = null;
        loadHistory();
      }
    } catch (error) {
      if (generation !== state.generation || state.job?.id !== jobId) return;
      setConnection("Mất kết nối", "offline");
      showError($("formError"), error.message);
      if (error.status === 404) {
        clearInterval(state.poll);
        state.poll = null;
      }
    } finally {
      if (pollToken === state.pollToken) state.polling = false;
    }
  }

  function startPolling() {
    clearInterval(state.poll);
    state.poll = null;
    state.pollToken += 1;
    state.polling = false;
    if (!state.job || !["queued", "running", "cancelling"].includes(state.job.status)) return;
    pollJob();
    state.poll = setInterval(pollJob, 1200);
  }

  async function cancelJob() {
    if (!state.job) return;
    const jobId = state.job.id;
    $("cancelButton").disabled = true;
    state.job = { ...state.job, status: "cancelling", message: "Đang dừng pipeline…" };
    renderJob();
    try {
      const payload = await request(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      if (state.job?.id !== jobId) return;
      state.job = payload.job;
      renderJob();
    } catch (error) {
      if (state.job?.id !== jobId) return;
      showError($("formError"), error.message);
    } finally {
      if (state.job?.id === jobId) $("cancelButton").disabled = state.job.status === "cancelling";
    }
  }

  function newJob() {
    clearInterval(state.poll);
    state.poll = null;
    state.pollToken += 1;
    state.polling = false;
    state.job = null;
    state.logSignature = "";
    sessionStorage.removeItem("jellydub.jobId");
    removeFile();
    $("jobCard").classList.add("hidden");
    $("uploadCard").classList.remove("hidden");
    showError($("formError"), "");
    loadHistory();
  }

  function openSettings(message = "") {
    $("apiUrlLabel").classList.toggle("hidden", !!configured.apiUrl || !!configured.local);
    $("apiUrl").value = state.base;
    $("accessCode").value = state.key;
    showError($("settingsError"), message);
    if (!$("settingsDialog").open) $("settingsDialog").showModal();
  }

  async function saveSettings(event) {
    event.preventDefault();
    const base = $("apiUrl").value.trim().replace(/\/$/, "");
    const key = $("accessCode").value;
    if (base) {
      try {
        const url = new URL(base);
        if (!["http:", "https:"].includes(url.protocol)) throw new Error();
      } catch {
        showError($("settingsError"), "Địa chỉ API phải bắt đầu bằng http:// hoặc https://.");
        return;
      }
    }
    const resumePolling = Boolean(state.poll);
    state.generation += 1;
    state.pollToken += 1;
    clearInterval(state.poll);
    state.poll = null;
    state.polling = false;
    $("saveSettings").disabled = true;
    let health;
    try {
      health = await probeBackend(base, key);
    } catch (error) {
      showError($("settingsError"), error.message || "Không kết nối được API. Kiểm tra địa chỉ, mã truy cập và CORS.");
      if (resumePolling) startPolling();
      return;
    } finally {
      $("saveSettings").disabled = false;
    }
    state.base = base;
    state.key = key;
    state.health = health;
    populateOptions();
    setConnection("Đã kết nối", "online");
    sessionStorage.setItem("jellydub.apiUrl", state.base);
    sessionStorage.setItem("jellydub.accessCode", state.key);
    $("settingsDialog").close();
    await loadHistory();
    showError($("formError"), "");

    state.job = null;
    $("jobCard").classList.add("hidden");
    $("uploadCard").classList.remove("hidden");
    const jobId = sessionStorage.getItem("jellydub.jobId");
    if (jobId) {
      try {
        state.job = (await request(`/api/jobs/${encodeURIComponent(jobId)}`)).job;
        renderJob();
        if (["queued", "running", "cancelling"].includes(state.job.status)) startPolling();
      } catch {
        sessionStorage.removeItem("jellydub.jobId");
      }
    }
  }

  $("videoInput").addEventListener("change", (event) => selectFile(event.target.files[0]));
  $("retryButton").addEventListener("click", async () => {
    if (!state.job) return;
    $("retryButton").disabled = true;
    try {
      state.job = (await request(`/api/jobs/${state.job.id}/retry`, { method: "POST" })).job;
      sessionStorage.setItem("jellydub.jobId", state.job.id);
      renderJob();
      startPolling();
      loadHistory();
    } catch (error) { showError($("jobError"), error.message); }
    finally { $("retryButton").disabled = false; }
  });
  $("saveLogButton").addEventListener("click", () => {
    if (!state.job) return;
    saveDiagnostic(state.job, `JellyDub-${state.job.id}.json`);
  });

  function saveDiagnostic(value, name) {
    const blob = new Blob([JSON.stringify(value, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  $("removeFile").addEventListener("click", removeFile);
  $("uploadForm").addEventListener("submit", (event) => { event.preventDefault(); upload(event.currentTarget); });
  $("cancelButton").addEventListener("click", cancelJob);
  $("newJobButton").addEventListener("click", newJob);
  $("settingsButton").addEventListener("click", () => openSettings());
  $("closeSettings").addEventListener("click", () => $("settingsDialog").close());
  $("settingsForm").addEventListener("submit", saveSettings);
  for (const type of ["dragenter", "dragover"]) {
    $("dropzone").addEventListener(type, (event) => { event.preventDefault(); $("dropzone").classList.add("dragging"); });
  }
  for (const type of ["dragleave", "drop"]) {
    $("dropzone").addEventListener(type, (event) => { event.preventDefault(); $("dropzone").classList.remove("dragging"); });
  }
  $("dropzone").addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));

  async function init() {
    if (configured.hosted && !state.base) {
      setConnection("Chưa có dịch vụ xử lý", "offline");
      $("submitButton").disabled = true;
      showError($("formError"), "Giao diện đã sẵn sàng. Dịch vụ xử lý video chưa được kết nối.");
      return;
    }
    if (await loadHealth({ quiet: true })) {
      if (state.health.auth_required) {
        if (!state.key) {
          openSettings("Máy chủ yêu cầu mã truy cập.");
          return;
        }
        try {
          await request("/api/auth");
        } catch {
          state.key = "";
          sessionStorage.removeItem("jellydub.accessCode");
          setConnection("Cần mã truy cập", "online");
          openSettings("Mã truy cập không hợp lệ hoặc đã hết hạn.");
          return;
        }
      }
      await loadHistory();
      const jobId = sessionStorage.getItem("jellydub.jobId");
      if (jobId) {
        try {
          state.job = (await request(`/api/jobs/${encodeURIComponent(jobId)}`)).job;
          renderJob();
          if (["queued", "running", "cancelling"].includes(state.job.status)) startPolling();
        } catch { /* job expired or server restarted */ }
      }
    } else {
      if (configured.local) showError($("formError"), "Chưa kết nối được JellyDub. Mở lại backend rồi tải lại trang.");
      else openSettings("Chưa kết nối được dịch vụ xử lý. Bấm Kết nối để thử lại; nếu trình duyệt hỏi quyền truy cập mạng, hãy chọn Cho phép.");
    }
  }
  init();
})();
