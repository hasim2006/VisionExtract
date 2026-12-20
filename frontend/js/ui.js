/**
 * UI Controller for detection cards, telemetry counters, tabs, and toast alerts.
 */

class UIController {
  constructor() {
    // Elements
    this.textList = document.getElementById('textDetectionsList');
    this.objectList = document.getElementById('objectDetectionsList');
    this.textCountBadge = document.getElementById('textCount');
    this.objectCountBadge = document.getElementById('objectCount');

    // Telemetry
    this.cameraFpsEl = document.getElementById('cameraFpsVal');
    this.aiFpsEl = document.getElementById('aiFpsVal');
    this.ocrFpsEl = document.getElementById('ocrFpsVal');
    this.latencyEl = document.getElementById('latencyVal');
    this.resolutionEl = document.getElementById('resolutionVal');

    // Status Badges
    this.cameraStatusPill = document.getElementById('cameraStatusPill');
    this.cameraStatusText = document.getElementById('cameraStatusText');
    this.aiStatusPill = document.getElementById('aiStatusPill');
    this.aiStatusText = document.getElementById('aiStatusText');

    // Camera Toolbar & Mirror Elements
    this.cameraDeviceLabel = document.getElementById('cameraDeviceLabel');
    this.cameraSelectWrapper = document.getElementById('cameraSelectWrapper');
    this.cameraDeviceSelect = document.getElementById('cameraDeviceSelect');
    this.deviceDot = document.querySelector('.device-dot');
    this.btnMirrorToggle = document.getElementById('btnMirrorToggle');
    this.mirrorToggleText = document.getElementById('mirrorToggleText');
    this.btnMirrorQuick = document.getElementById('btnMirrorQuick');
    this.quickMirrorText = document.getElementById('quickMirrorText');
    this.mirrorHudVal = document.getElementById('mirrorHudVal');
    this.cameraErrorBanner = document.getElementById('cameraErrorBanner');
    this.cameraErrorText = document.getElementById('cameraErrorText');
    this.btnRetryCamera = document.getElementById('btnRetryCamera');
    this.btnToolbarStop = document.getElementById('btnToolbarStop');

    // Active tab ('text' or 'objects')
    this.activeTab = 'text';

    // Callbacks
    this.onCopyText = null;
    this.onCopyLabel = null;
    this.onCopyImage = null;

    this._initTabs();
  }

  _initTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        tabBtns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.activeTab = btn.dataset.tab;

        if (this.activeTab === 'text') {
          this.textList.style.display = 'flex';
          this.objectList.style.display = 'none';
        } else {
          this.textList.style.display = 'none';
          this.objectList.style.display = 'flex';
        }
      });
    });
  }

  setMirrorState(isMirrored) {
    const label = isMirrored ? 'Mirror: ON' : 'Mirror: OFF';

    if (this.btnMirrorToggle && this.mirrorToggleText) {
      this.mirrorToggleText.textContent = `↔ ${label}`;
      if (isMirrored) {
        this.btnMirrorToggle.classList.add('active');
      } else {
        this.btnMirrorToggle.classList.remove('active');
      }
    }

    if (this.btnMirrorQuick && this.quickMirrorText) {
      this.quickMirrorText.textContent = label;
      if (isMirrored) {
        this.btnMirrorQuick.classList.add('btn-primary');
        this.btnMirrorQuick.classList.remove('btn-secondary');
      } else {
        this.btnMirrorQuick.classList.remove('btn-primary');
        this.btnMirrorQuick.classList.add('btn-secondary');
      }
    }

    if (this.mirrorHudVal) {
      this.mirrorHudVal.textContent = isMirrored ? 'ON' : 'OFF';
      this.mirrorHudVal.className = isMirrored ? 'metric-value cyan' : 'metric-value';
    }
  }

  setCameraDevice(deviceName, devices = [], activeDeviceId = null) {
    if (this.cameraDeviceLabel) {
      this.cameraDeviceLabel.textContent = deviceName ? `Camera: ${deviceName}` : 'Camera: Not Started';
    }

    if (this.cameraSelectWrapper && this.cameraDeviceSelect) {
      if (devices.length > 1) {
        this.cameraDeviceSelect.innerHTML = '';
        devices.forEach((d, i) => {
          const opt = document.createElement('option');
          opt.value = d.deviceId || '';
          opt.textContent = d.label || `Camera ${i + 1}`;
          opt.selected = d.deviceId === activeDeviceId;
          this.cameraDeviceSelect.appendChild(opt);
        });
        this.cameraSelectWrapper.style.display = 'inline-flex';
      } else {
        this.cameraSelectWrapper.style.display = 'none';
      }
    }
  }

  setCameraError(message, onRetry) {
    if (this.cameraErrorBanner && this.cameraErrorText) {
      this.cameraErrorText.textContent = message;
      this.cameraErrorBanner.style.display = 'flex';
    }
    if (this.btnRetryCamera) {
      this.btnRetryCamera.onclick = () => {
        this.clearCameraError();
        if (onRetry) onRetry();
      };
    }
  }

  clearCameraError() {
    if (this.cameraErrorBanner) {
      this.cameraErrorBanner.style.display = 'none';
    }
  }

  setCameraStatus(status) {
    if (!this.cameraStatusPill || !this.cameraStatusText) return;
    this.cameraStatusPill.className = 'status-pill';

    if (this.deviceDot) {
      this.deviceDot.className = 'device-dot';
    }

    if (status === 'active') {
      this.cameraStatusPill.classList.add('active');
      this.cameraStatusText.textContent = 'Camera: ACTIVE';
      if (this.deviceDot) this.deviceDot.classList.add('active');
      if (this.btnToolbarStop) this.btnToolbarStop.style.display = 'inline-flex';
      this.clearCameraError();
    } else if (status === 'requesting') {
      this.cameraStatusPill.classList.add('connecting');
      this.cameraStatusText.textContent = 'Camera: REQUESTING...';
      if (this.deviceDot) this.deviceDot.classList.add('switching');
      this.clearCameraError();
    } else if (status === 'switching') {
      this.cameraStatusPill.classList.add('connecting');
      this.cameraStatusText.textContent = 'Camera: SWITCHING...';
      if (this.deviceDot) this.deviceDot.classList.add('switching');
    } else if (status === 'error') {
      this.cameraStatusPill.classList.add('error');
      this.cameraStatusText.textContent = 'Camera: ERROR';
      if (this.btnToolbarStop) this.btnToolbarStop.style.display = 'none';
    } else {
      this.cameraStatusText.textContent = 'Camera: INACTIVE';
      if (this.btnToolbarStop) this.btnToolbarStop.style.display = 'none';
      this.clearCameraError();
    }
  }

  setAiStatus(status) {
    if (!this.aiStatusPill || !this.aiStatusText) return;
    this.aiStatusPill.className = 'status-pill';

    if (status === 'live') {
      this.aiStatusPill.classList.add('active');
      this.aiStatusText.textContent = 'AI: LIVE';
    } else if (status === 'connecting') {
      this.aiStatusPill.classList.add('connecting');
      this.aiStatusText.textContent = 'AI: CONNECTING...';
    } else {
      this.aiStatusPill.classList.add('error');
      this.aiStatusText.textContent = 'AI: OFFLINE';
    }
  }

  updateTelemetry(stats) {
    if (stats.cameraFps !== undefined && this.cameraFpsEl) {
      this.cameraFpsEl.textContent = `${stats.cameraFps} FPS`;
    }
    if (stats.inferenceFps !== undefined && this.aiFpsEl) {
      this.aiFpsEl.textContent = `${stats.inferenceFps} FPS`;
    }
    if (stats.ocrFps !== undefined && this.ocrFpsEl) {
      this.ocrFpsEl.textContent = `${stats.ocrFps} FPS`;
    }
    if (stats.latencyMs !== undefined && this.latencyEl) {
      this.latencyEl.textContent = `${stats.latencyMs} ms`;
    }
    if (stats.resolution && this.resolutionEl) {
      this.resolutionEl.textContent = stats.resolution;
    }
  }

  renderDetections(data) {
    const textDetections = data.text || [];
    const objectDetections = data.objects || [];

    // Update tab count badges
    if (this.textCountBadge) this.textCountBadge.textContent = textDetections.length;
    if (this.objectCountBadge) this.objectCountBadge.textContent = objectDetections.length;

    // Render Text Cards
    this._renderTextCards(textDetections);

    // Render Object Cards
    this._renderObjectCards(objectDetections);
  }

  _renderTextCards(items) {
    if (!this.textList) return;

    if (items.length === 0) {
      this.textList.innerHTML = `
        <div class="empty-state">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <path d="M4 7V4h16v3M9 20h6M12 4v16"/>
          </svg>
          <div>No text detected</div>
          <div style="font-size: 0.75rem; color: var(--text-dim)">Point camera at books, labels, or signs</div>
        </div>`;
      return;
    }

    let html = '';
    items.forEach((item, idx) => {
      const conf = Math.round(item.confidence * 100);
      const val = this._escapeHtml(item.value);
      const stableBadge = item.stable ? '<span class="badge-stable">STABLE</span>' : '';

      html += `
        <div class="detection-card type-text" data-id="${item.id || idx}">
          <div class="card-header">
            <div class="card-title">${val}</div>
            <div class="card-badges">
              <span class="badge-confidence">${conf}%</span>
              ${stableBadge}
            </div>
          </div>
          <div class="card-actions">
            <button class="btn-action btn-copy-text" data-text="${val}">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
              </svg>
              COPY
            </button>
          </div>
        </div>`;
    });

    this.textList.innerHTML = html;

    // Attach listeners
    this.textList.querySelectorAll('.btn-copy-text').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        const text = btn.getAttribute('data-text');
        if (this.onCopyText) this.onCopyText(text, btn);
      });
    });
  }

  _renderObjectCards(items) {
    if (!this.objectList) return;

    if (items.length === 0) {
      this.objectList.innerHTML = `
        <div class="empty-state">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
            <circle cx="8.5" cy="8.5" r="1.5"></circle>
            <polyline points="21 15 16 10 5 21"></polyline>
          </svg>
          <div>No objects detected</div>
          <div style="font-size: 0.75rem; color: var(--text-dim)">Point camera at people, laptops, phones, cups</div>
        </div>`;
      return;
    }

    let html = '';
    items.forEach((item, idx) => {
      const conf = Math.round(item.confidence * 100);
      const label = this._escapeHtml(item.label);
      const stableBadge = item.stable ? '<span class="badge-stable">STABLE</span>' : '';
      const bboxStr = JSON.stringify(item.bbox);

      html += `
        <div class="detection-card type-object" data-id="${item.id || idx}">
          <div class="card-header">
            <div class="card-title" style="text-transform: capitalize;">${label}</div>
            <div class="card-badges">
              <span class="badge-confidence">${conf}%</span>
              ${stableBadge}
            </div>
          </div>
          <div class="card-actions">
            <button class="btn-action btn-copy-label" data-label="${label}">
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"></path>
                <line x1="7" y1="7" x2="7.01" y2="7"></line>
              </svg>
              LABEL
            </button>
            <button class="btn-action btn-copy-image" data-label="${label}" data-bbox='${bboxStr}'>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect>
                <circle cx="8.5" cy="8.5" r="1.5"></circle>
                <polyline points="21 15 16 10 5 21"></polyline>
              </svg>
              IMAGE
            </button>
          </div>
        </div>`;
    });

    this.objectList.innerHTML = html;

    // Attach listeners
    this.objectList.querySelectorAll('.btn-copy-label').forEach((btn) => {
      btn.addEventListener('click', () => {
        const label = btn.getAttribute('data-label');
        if (this.onCopyLabel) this.onCopyLabel(label, btn);
      });
    });

    this.objectList.querySelectorAll('.btn-copy-image').forEach((btn) => {
      btn.addEventListener('click', () => {
        const label = btn.getAttribute('data-label');
        const bbox = JSON.parse(btn.getAttribute('data-bbox'));
        if (this.onCopyImage) this.onCopyImage(bbox, label, btn);
      });
    });
  }

  showToast(message, type = 'info') {
    let container = document.querySelector('.toast-container');
    if (!container) {
      container = document.createElement('div');
      container.className = 'toast-container';
      document.body.appendChild(container);
    }

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    let icon = '';
    if (type === 'success') {
      icon = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>';
    } else if (type === 'error') {
      icon = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>';
    } else {
      icon = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="16" x2="12" y2="12"></line><line x1="12" y1="8" x2="12.01" y2="8"></line></svg>';
    }

    toast.innerHTML = `${icon} <span>${this._escapeHtml(message)}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }

  _escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }
}
