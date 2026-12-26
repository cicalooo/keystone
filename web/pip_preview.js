/**
 * Inline live latent preview card + draggable floating PiP & OS native video PiP controller.
 * Consumes `minimax_h3_preview` payloads (video/mp4, image/webp, image/jpeg) and finished MP4 URLs.
 */

export function b64ToBlobUrl(b64, mime) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i += 1) {
    bytes[i] = bin.charCodeAt(i);
  }
  const blob = new Blob([bytes], { type: mime });
  return URL.createObjectURL(blob);
}

export class PipPreviewController {
  constructor(onInsertRef) {
    this.onInsertRef = onInsertRef;
    this.win = document.getElementById("pip-window");
    this.handle = document.getElementById("pip-drag-handle");
    this.titleEl = document.getElementById("pip-title");
    this.stepEl = document.getElementById("pip-step");
    this.videoEl = document.getElementById("pip-video");
    this.imgEl = document.getElementById("pip-img");
    this.placeholderEl = document.getElementById("pip-placeholder");
    this.dotEl = document.getElementById("pip-dot");
    this.metaEl = document.getElementById("pip-meta");
    this.insertBtn = document.getElementById("btn-pip-insert-ref");
    this.muteBtn = document.getElementById("btn-pip-mute");

    this.activeJobId = null;
    this.activePromptId = null;
    this.activeRelPath = null;
    this.isMuted = true;
    this._blobUrl = null;
    this.autoOpenEnabled = false;
    this.userOpened = false;

    this._bindEvents();
    this._syncMuteUI();
  }

  setAutoOpen(enabled) {
    this.autoOpenEnabled = !!enabled;
  }

  markUserOpened() {
    this.userOpened = true;
  }

  _mayAutoOpen() {
    return this.autoOpenEnabled || this.userOpened;
  }

  _syncMuteUI() {
    if (!this.muteBtn) return;
    this.muteBtn.textContent = this.isMuted ? "🔇" : "🔊";
    this.muteBtn.title = this.isMuted ? "Unmute PiP video" : "Mute PiP video";
  }

  _bindEvents() {
    document.getElementById("btn-pip-close").addEventListener("click", () => this.hide());
    document.getElementById("btn-pip-native").addEventListener("click", () => this.requestNativePip());
    if (this.muteBtn) {
      this.muteBtn.addEventListener("click", () => {
        this.isMuted = !this.isMuted;
        if (this.videoEl) this.videoEl.muted = this.isMuted;
        this._syncMuteUI();
      });
    }
    if (this.videoEl) {
      this.videoEl.addEventListener("volumechange", () => {
        if (this.videoEl.classList.contains("hidden")) return;
        const m = !!(this.videoEl.muted || this.videoEl.volume === 0);
        if (m !== this.isMuted) {
          this.isMuted = m;
          this._syncMuteUI();
        }
      });
    }
    this.insertBtn.addEventListener("click", () => {
      if (this.activeRelPath && this.onInsertRef) {
        this.onInsertRef(this.activeRelPath);
      }
    });

    // Drag floating PiP window by header
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let origLeft = 0;
    let origTop = 0;

    this.handle.addEventListener("mousedown", (e) => {
      if (e.target.closest("button")) return;
      dragging = true;
      const rect = this.win.getBoundingClientRect();
      startX = e.clientX;
      startY = e.clientY;
      origLeft = rect.left;
      origTop = rect.top;
      this.win.style.right = "auto";
      this.win.style.bottom = "auto";
      this.win.style.left = `${origLeft}px`;
      this.win.style.top = `${origTop}px`;
      e.preventDefault();
    });

    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      const nx = Math.max(8, Math.min(window.innerWidth - 120, origLeft + (e.clientX - startX)));
      const ny = Math.max(48, Math.min(window.innerHeight - 80, origTop + (e.clientY - startY)));
      this.win.style.left = `${nx}px`;
      this.win.style.top = `${ny}px`;
    });

    window.addEventListener("mouseup", () => {
      dragging = false;
    });
  }

  _revokeBlob() {
    if (this._blobUrl) {
      URL.revokeObjectURL(this._blobUrl);
      this._blobUrl = null;
    }
  }

  openForJob({ jobId, promptId, title, step = 0, total = 8 }) {
    this.activeJobId = jobId || null;
    this.activePromptId = promptId || null;
    this.activeRelPath = null;
    if (!this._mayAutoOpen()) return;
    this.titleEl.textContent = title || "Live Latent Preview";
    this.stepEl.textContent = total ? `Step ${step}/${total}` : "Queued";
    this.dotEl.className = "status-dot dot-amber";
    if (this.muteBtn) this.muteBtn.classList.remove("hidden");
    const nativeBtn = document.getElementById("btn-pip-native");
    if (nativeBtn) nativeBtn.classList.remove("hidden");
    this.insertBtn.classList.add("hidden");
    this.win.classList.remove("hidden");
  }

  openForOutput({ url, relPath, title, kind = null }) {
    this._revokeBlob();
    this.activeJobId = null;
    this.activePromptId = null;
    this.activeRelPath = relPath || null;
    if (!this._mayAutoOpen()) return;
    const isImage = kind
      ? kind !== "video"
      : /\.(png|jpe?g|webp|gif|bmp)(\?|$)/i.test(String(url || ""));
    this.titleEl.textContent = title || (isImage ? "Image Preview" : "Render Preview");
    this.dotEl.className = "status-dot dot-green";
    this.placeholderEl.classList.add("hidden");
    if (isImage) {
      this.stepEl.textContent = "Final Image";
      this.metaEl.textContent = "Static Image";
      try { this.videoEl.pause(); } catch {}
      this.videoEl.removeAttribute("src");
      this.videoEl.load();
      this.videoEl.classList.add("hidden");
      if (this.muteBtn) this.muteBtn.classList.add("hidden");
      const nativeBtn = document.getElementById("btn-pip-native");
      if (nativeBtn) nativeBtn.classList.add("hidden");
      this.imgEl.src = url;
      this.imgEl.classList.remove("hidden");
    } else {
      this.stepEl.textContent = "Final MP4";
      this.metaEl.textContent = "NVENC H.264 + Audio";
      if (this.muteBtn) this.muteBtn.classList.remove("hidden");
      const nativeBtn = document.getElementById("btn-pip-native");
      if (nativeBtn) nativeBtn.classList.remove("hidden");
      this.imgEl.classList.add("hidden");
      this.imgEl.removeAttribute("src");
      this.videoEl.src = url;
      this.videoEl.muted = this.isMuted;
      this._syncMuteUI();
      this.videoEl.classList.remove("hidden");
      this.videoEl.play().catch(() => {});
    }
    if (relPath) this.insertBtn.classList.remove("hidden");
    this.win.classList.remove("hidden");
  }

  openManual({ url, relPath, title, kind = null }) {
    this.userOpened = true;
    this.openForOutput({ url, relPath, title, kind });
  }

  hide() {
    this.win.classList.add("hidden");
    try { this.videoEl.pause(); } catch {}
    this.userOpened = false;
  }

  matches(promptId, jobId) {
    if (this.win.classList.contains("hidden")) return false;
    if (this.activePromptId && promptId && this.activePromptId === promptId) return true;
    if (this.activeJobId && jobId && this.activeJobId === jobId) return true;
    return !this.activePromptId && !this.activeJobId;
  }

  applyLivePreview(promptId, jobId, payload) {
    if (!this.matches(promptId, jobId)) return;
    if (!this.activePromptId && promptId) this.activePromptId = promptId;
    if (!this.activeJobId && jobId) this.activeJobId = jobId;

    if (payload.step !== undefined) {
      this.stepEl.textContent = `${payload.pass ? `${payload.pass} · ` : ""}Step ${payload.step}${payload.total ? `/${payload.total}` : ""}`;
    }
    const rawSrc = String(payload.source || "taehv");
    const srcLabel = rawSrc === "comfy_native"
      ? "ComfyUI Native"
      : (rawSrc === "keystone_taehv" ? "Keystone TAEHV" : rawSrc);
    const fpsLabel = payload.fps ? `${payload.fps}fps` : "";
    this.metaEl.textContent = `${srcLabel} ${fpsLabel}`.trim();
    this.dotEl.className = "status-dot dot-amber";

    if (!payload.image || !payload.mime) return;
    this.placeholderEl.classList.add("hidden");

    if (payload.mime === "video/mp4") {
      if (this.muteBtn) this.muteBtn.classList.remove("hidden");
      const nativeBtn = document.getElementById("btn-pip-native");
      if (nativeBtn) nativeBtn.classList.remove("hidden");
      const prevTime = this.videoEl.currentTime || 0;
      const nextUrl = b64ToBlobUrl(payload.image, "video/mp4");
      this._revokeBlob();
      this._blobUrl = nextUrl;
      this.imgEl.classList.add("hidden");
      this.videoEl.muted = true;
      this.videoEl.src = nextUrl;
      this.videoEl.classList.remove("hidden");
      this.videoEl.onloadedmetadata = () => {
        if (prevTime > 0 && Number.isFinite(this.videoEl.duration) && prevTime < this.videoEl.duration) {
          this.videoEl.currentTime = prevTime;
        }
        this.videoEl.play().catch(() => {});
      };
    } else {
      if (this.muteBtn) this.muteBtn.classList.add("hidden");
      const nativeBtn = document.getElementById("btn-pip-native");
      if (nativeBtn) nativeBtn.classList.add("hidden");
      this.videoEl.pause();
      this.videoEl.removeAttribute("src");
      this.videoEl.classList.add("hidden");
      this.imgEl.src = `data:${payload.mime};base64,${payload.image}`;
      this.imgEl.classList.remove("hidden");
    }
  }

  applyJobDone(promptId, jobId, outputs) {
    if (!this.matches(promptId, jobId)) return;
    const firstOut = (outputs || []).find((o) => o.kind === "video") || (outputs || [])[0];
    if (!firstOut) return;
    this.openForOutput({ url: firstOut.url, relPath: firstOut.rel_path, title: firstOut.filename, kind: firstOut.kind });
  }

  applyJobError(promptId, jobId, errorText) {
    if (!this.matches(promptId, jobId)) return;
    this._revokeBlob();
    this.stepEl.textContent = "Error";
    this.dotEl.className = "status-dot dot-red";
    this.metaEl.textContent = "ComfyUI error";
    this.videoEl.pause();
    this.videoEl.classList.add("hidden");
    this.imgEl.classList.add("hidden");
    this.placeholderEl.textContent = `Render failed: ${errorText || "Unknown ComfyUI error"}`;
    this.placeholderEl.style.color = "#fca5a5";
    this.placeholderEl.classList.remove("hidden");
  }

  applyJobCancelled(promptId, jobId, message = "Stopped by user") {
    if (!this.matches(promptId, jobId)) return;
    this._revokeBlob();
    this.activeJobId = null;
    this.activePromptId = null;
    this.stepEl.textContent = "Stopped";
    this.dotEl.className = "status-dot dot-muted";
    this.metaEl.textContent = "Cancelled";
    this.videoEl.pause();
    this.videoEl.classList.add("hidden");
    this.imgEl.classList.add("hidden");
    this.placeholderEl.textContent = message || "Stopped by user";
    this.placeholderEl.style.color = "#cbd5e1";
    this.placeholderEl.classList.remove("hidden");
  }

  async requestNativePip() {
    if (!this.videoEl.classList.contains("hidden") && document.pictureInPictureEnabled) {
      try {
        if (document.pictureInPictureElement) {
          await document.exitPictureInPicture();
        } else {
          await this.videoEl.requestPictureInPicture();
        }
      } catch {
        // User gesture or codec constraint; in-app PiP remains active.
      }
    }
  }
}
