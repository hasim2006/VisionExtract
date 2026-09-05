/**
 * Main Application Orchestrator for VisionExtract.
 * Wires together CameraManager, Sampler, WebSocket, Overlay, Clipboard, and UI.
 */

document.addEventListener('DOMContentLoaded', () => {
  // 1. DOM Elements
  const videoEl = document.getElementById('cameraVideo');
  const overlayCanvas = document.getElementById('overlayCanvas');
  const placeholderEl = document.getElementById('cameraPlaceholder');
  const startBtn = document.getElementById('btnStartCamera');
  const stopBtn = document.getElementById('btnStopCamera');
  const switchCamBtn = document.getElementById('btnSwitchCam');
  const btnFlipCamera = document.getElementById('btnFlipCamera');
  const btnToolbarStop = document.getElementById('btnToolbarStop');
  const btnMirrorToggle = document.getElementById('btnMirrorToggle');
  const btnMirrorQuick = document.getElementById('btnMirrorQuick');
  const cameraDeviceSelect = document.getElementById('cameraDeviceSelect');
  const demoBtn = document.getElementById('btnDemoMode');
  const simulationBanner = document.getElementById('simulationBanner');

  // Settings Elements
  const settingsBtn = document.getElementById('btnSettings');
  const settingsModal = document.getElementById('settingsModal');
  const closeSettingsBtn = document.getElementById('btnCloseSettings');
  const saveSettingsBtn = document.getElementById('btnSaveSettings');
  const fpsRange = document.getElementById('fpsRange');
  const fpsRangeVal = document.getElementById('fpsRangeVal');
  const qualityRange = document.getElementById('qualityRange');
  const qualityRangeVal = document.getElementById('qualityRangeVal');

  // 2. Instantiate Components
  const ui = new UIController();
  const clipboard = new ClipboardManager((msg, type) => ui.showToast(msg, type));
  const camera = window.CameraManager ? new window.CameraManager(videoEl) : new CameraManager(videoEl);
  const sampler = new FrameSampler(videoEl, { fps: 8, maxWidth: 640, maxHeight: 480, quality: 0.75 });
  const overlay = new OverlayRenderer(overlayCanvas, videoEl);
  const ws = new VisionWebSocket();

  let isDemoActive = false;
  let demoAnimationId = null;
  let demoCanvas = null;
  let copyOrientationMode = 'natural'; // 'natural' | 'preview'

  // 3. Connect CameraManager State & Events
  camera.onStateChange((state) => {
    ui.setCameraStatus(state.status);
    ui.setMirrorState(state.mirror);
    ui.setCameraDevice(state.deviceName, state.availableDevices, state.deviceId);
    overlay.setMirrored(state.mirror);

    if (state.status === 'active') {
      placeholderEl.classList.add('hidden');
      startBtn.disabled = true;
      stopBtn.disabled = false;
      if (switchCamBtn) switchCamBtn.disabled = false;
      if (btnFlipCamera) btnFlipCamera.disabled = false;

      // Ensure frame sampling & overlay loop are active
      if (!sampler.isRunning) {
        sampler.start((frameId, blob, width, height) => {
          ws.sendFrame(frameId, blob);
        });
      }
      if (!overlay.isRunning) {
        overlay.start();
      }

      ui.updateTelemetry({
        resolution: `${videoEl.videoWidth || 640}x${videoEl.videoHeight || 480}`,
      });
    } else if (state.status === 'switching') {
      ui.showToast('Switching camera stream...', 'info');
    } else if (state.status === 'inactive' || state.status === 'error') {
      if (!isDemoActive) {
        placeholderEl.classList.remove('hidden');
      }
      startBtn.disabled = false;
      stopBtn.disabled = true;
      if (switchCamBtn) switchCamBtn.disabled = true;
      if (btnFlipCamera) btnFlipCamera.disabled = true;
      sampler.stop();
      overlay.stop();
    }
  });

  camera.onFpsUpdate((fps) => {
    ui.updateTelemetry({ cameraFps: fps });
  });

  camera.onError((err) => {
    ui.setCameraError(err.message, async () => {
      try {
        await camera.startCamera();
      } catch (e) {
        console.error('Retry camera failed:', e);
      }
    });
  });

  // 4. Connect WebSocket Events
  ws.onOpen = () => {
    ui.setAiStatus('live');
    ui.showToast('Connected to AI Vision Server', 'success');
  };

  ws.onClose = () => {
    ui.setAiStatus('disconnected');
  };

  ws.onError = () => {
    ui.setAiStatus('disconnected');
    ui.showToast('AI backend disconnected. Attempting reconnect...', 'error');
  };

  ws.onTelemetryUpdate = (telemetry) => {
    ui.updateTelemetry(telemetry);
  };

  ws.onDetectionResult = (data) => {
    overlay.updateDetections(data, sampler.canvas.width, sampler.canvas.height);
    ui.renderDetections(data);
  };

  // Connect WebSocket
  ws.connect();

  // 5. Connect UI Clipboard Handlers
  ui.onCopyText = (text, btn) => {
    clipboard.copyText(text, btn, 'Text Copied!');
  };

  ui.onCopyLabel = (label, btn) => {
    clipboard.copyText(label, btn, 'Label Copied!');
  };

  ui.onCopyImage = (bbox, label, btn) => {
    // Determine whether to mirror the visual crop
    const isMirrored = camera.state.mirror || (isDemoActive && videoEl.classList.contains('mirrored'));
    const shouldMirrorCrop = isMirrored && copyOrientationMode === 'preview';

    const cropCanvas = sampler.cropObject(
      bbox,
      sampler.canvas.width,
      sampler.canvas.height,
      { mirror: shouldMirrorCrop }
    );

    if (cropCanvas) {
      clipboard.copyImageCrop(cropCanvas, label, btn);
    } else {
      ui.showToast('Could not extract image crop from current frame', 'error');
    }
  };

  // 6. Camera Actions & Device Switching
  const handleStartCamera = async (deviceId = null) => {
    if (isDemoActive) stopDemoMode();
    try {
      await camera.startCamera({ deviceId });
      const dev = camera.getCurrentDevice();
      ui.showToast(`Camera active: ${dev && dev.label ? dev.label : 'Webcam'}`, 'success');
    } catch (err) {
      ui.showToast(err.message, 'error');
    }
  };

  startBtn.addEventListener('click', () => handleStartCamera());

  const handleStopCamera = () => {
    if (isDemoActive) {
      stopDemoMode();
    } else {
      camera.stopCamera();
    }
    ui.showToast('Camera stopped', 'info');
  };

  stopBtn.addEventListener('click', handleStopCamera);
  if (btnToolbarStop) btnToolbarStop.addEventListener('click', handleStopCamera);

  // Flip Camera Action
  const handleFlipCamera = async () => {
    if (isDemoActive) {
      ui.showToast('Demo Mode stream active. Switch to real camera to flip devices.', 'info');
      return;
    }

    if (!camera.state.active) {
      await handleStartCamera();
      return;
    }

    try {
      const res = await camera.switchCamera();
      if (res.success) {
        const name = res.device && res.device.label ? res.device.label : (camera.state.facingMode === 'user' ? 'Front Camera' : 'Rear Camera');
        ui.showToast(`Switched camera to: ${name}`, 'success');
      } else {
        ui.showToast(res.reason || 'Only one camera detected', 'info');
      }
    } catch (err) {
      ui.showToast(err.message, 'error');
    }
  };

  if (btnFlipCamera) btnFlipCamera.addEventListener('click', handleFlipCamera);
  if (switchCamBtn) switchCamBtn.addEventListener('click', handleFlipCamera);

  // Camera Dropdown Selector
  if (cameraDeviceSelect) {
    cameraDeviceSelect.addEventListener('change', async () => {
      const selectedId = cameraDeviceSelect.value;
      if (selectedId && camera.state.active) {
        try {
          await camera.startCamera({ deviceId: selectedId });
          const dev = camera.getCurrentDevice();
          ui.showToast(`Active camera: ${dev ? dev.label : 'Webcam'}`, 'success');
        } catch (err) {
          ui.showToast(err.message, 'error');
        }
      }
    });
  }

  // 7. Mirror Controls & Keyboard Shortcut
  const handleToggleMirror = () => {
    if (isDemoActive) {
      // Allow mirroring demo feed
      const isMirrored = videoEl.classList.toggle('mirrored');
      overlay.setMirrored(isMirrored);
      ui.setMirrorState(isMirrored);
      ui.showToast(`Mirror ${isMirrored ? 'ON' : 'OFF'}`, 'info');
      return;
    }

    const nextMirror = camera.toggleMirror();
    ui.showToast(`Mirror ${nextMirror ? 'ON' : 'OFF'}`, 'info');
  };

  if (btnMirrorToggle) btnMirrorToggle.addEventListener('click', handleToggleMirror);
  if (btnMirrorQuick) btnMirrorQuick.addEventListener('click', handleToggleMirror);

  // Keyboard shortcut: M (or m)
  window.addEventListener('keydown', (e) => {
    if (e.key === 'm' || e.key === 'M') {
      const tag = document.activeElement ? document.activeElement.tagName.toLowerCase() : '';
      if (
        tag === 'input' ||
        tag === 'textarea' ||
        tag === 'select' ||
        document.activeElement?.isContentEditable
      ) {
        return; // Do not intercept typing in input fields
      }
      e.preventDefault();
      handleToggleMirror();
    }
  });

  // 8. Synthetic Demo Mode
  demoBtn.addEventListener('click', () => {
    if (isDemoActive) {
      stopDemoMode();
    } else {
      startDemoMode();
    }
  });

  function startDemoMode() {
    if (camera.state.active) camera.stopCamera();
    isDemoActive = true;
    simulationBanner.classList.add('visible');
    placeholderEl.classList.add('hidden');
    demoBtn.textContent = 'Exit Demo';
    demoBtn.classList.add('btn-danger');
    startBtn.disabled = true;
    stopBtn.disabled = false;
    if (btnFlipCamera) btnFlipCamera.disabled = false;
    if (btnToolbarStop) btnToolbarStop.style.display = 'inline-flex';

    demoCanvas = document.createElement('canvas');
    demoCanvas.width = 640;
    demoCanvas.height = 480;
    const demoCtx = demoCanvas.getContext('2d');

    const stream = demoCanvas.captureStream(30);
    videoEl.srcObject = stream;
    videoEl.play();

    let angle = 0;
    const renderDemo = () => {
      if (!isDemoActive) return;
      angle += 0.02;

      // Dark futuristic background grid
      demoCtx.fillStyle = '#090d16';
      demoCtx.fillRect(0, 0, 640, 480);

      demoCtx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
      demoCtx.lineWidth = 1;
      for (let x = 0; x < 640; x += 40) {
        demoCtx.beginPath();
        demoCtx.moveTo(x, 0);
        demoCtx.lineTo(x, 480);
        demoCtx.stroke();
      }
      for (let y = 0; y < 480; y += 40) {
        demoCtx.beginPath();
        demoCtx.moveTo(0, y);
        demoCtx.lineTo(640, y);
        demoCtx.stroke();
      }

      // Draw Synthetic "Laptop" mockup
      const laptopX = 220 + Math.sin(angle) * 30;
      const laptopY = 200;
      demoCtx.fillStyle = '#334155';
      demoCtx.fillRect(laptopX, laptopY, 200, 130);
      demoCtx.fillStyle = '#0f172a';
      demoCtx.fillRect(laptopX + 10, laptopY + 10, 180, 110);
      demoCtx.fillStyle = '#00f0ff';
      demoCtx.font = 'bold 14px Inter, sans-serif';
      demoCtx.fillText('AI COMPUTER', laptopX + 45, laptopY + 65);

      // Draw Synthetic Text Labels
      demoCtx.fillStyle = '#ffffff';
      demoCtx.font = 'bold 24px Inter, sans-serif';
      demoCtx.fillText('VISION EXTRACT DEMO', 160, 80);

      demoCtx.font = 'bold 16px Inter, sans-serif';
      demoCtx.fillStyle = '#fbbf24';
      demoCtx.fillText('PADDLE OCR & YOLO TEST', 190, 120);

      // Draw Synthetic "Coffee Cup"
      const cupX = 100;
      const cupY = 280;
      demoCtx.fillStyle = '#e2e8f0';
      demoCtx.beginPath();
      demoCtx.arc(cupX + 25, cupY + 40, 30, 0, Math.PI * 2);
      demoCtx.fill();
      demoCtx.fillStyle = '#475569';
      demoCtx.font = 'bold 12px Inter, sans-serif';
      demoCtx.fillText('HOT COFFEE', cupX - 10, cupY + 90);

      demoAnimationId = requestAnimationFrame(renderDemo);
    };

    renderDemo();

    sampler.start((frameId, blob, width, height) => {
      ws.sendFrame(frameId, blob);
    });
    overlay.start();

    ui.setCameraStatus('active');
    ui.setCameraDevice('Synthetic Demo Feed (640x480)', [], null);
    ui.updateTelemetry({ cameraFps: 30, resolution: '640x480 (Demo)' });
    ui.showToast('Synthetic Test Stream running. AI inference active!', 'success');
  }

  function stopDemoMode() {
    isDemoActive = false;
    if (demoAnimationId) {
      cancelAnimationFrame(demoAnimationId);
      demoAnimationId = null;
    }
    simulationBanner.classList.remove('visible');
    demoBtn.textContent = 'Demo Mode';
    demoBtn.classList.remove('btn-danger');
    videoEl.srcObject = null;
    placeholderEl.classList.remove('hidden');
    sampler.stop();
    overlay.stop();
    startBtn.disabled = false;
    stopBtn.disabled = true;
    if (btnFlipCamera) btnFlipCamera.disabled = true;
    if (btnToolbarStop) btnToolbarStop.style.display = 'none';
    ui.setCameraStatus('inactive');
    ui.setCameraDevice(null, [], null);
  }

  // 9. Settings Modal Handlers
  if (settingsBtn && settingsModal) {
    settingsBtn.addEventListener('click', () => {
      settingsModal.classList.add('open');
    });

    closeSettingsBtn.addEventListener('click', () => {
      settingsModal.classList.remove('open');
    });

    // Copy Orientation Radio Change
    const radioInputs = settingsModal.querySelectorAll('input[name="copyOrientation"]');
    radioInputs.forEach((radio) => {
      radio.addEventListener('change', (e) => {
        if (e.target.checked) {
          copyOrientationMode = e.target.value;
        }
      });
    });

    saveSettingsBtn.addEventListener('click', () => {
      const newFps = parseInt(fpsRange.value, 10);
      const newQual = parseFloat(qualityRange.value);
      sampler.setFps(newFps);
      sampler.setQuality(newQual);

      const checkedRadio = settingsModal.querySelector('input[name="copyOrientation"]:checked');
      if (checkedRadio) {
        copyOrientationMode = checkedRadio.value;
      }

      settingsModal.classList.remove('open');
      ui.showToast(`Settings applied: ${newFps} FPS, Quality ${Math.round(newQual * 100)}%, Orientation: ${copyOrientationMode}`, 'success');
    });

    fpsRange.addEventListener('input', () => {
      fpsRangeVal.textContent = `${fpsRange.value} FPS`;
    });

    qualityRange.addEventListener('input', () => {
      qualityRangeVal.textContent = `${Math.round(qualityRange.value * 100)}%`;
    });

    // Close modal on backdrop tap
    settingsModal.addEventListener('click', (e) => {
      if (e.target === settingsModal) {
        settingsModal.classList.remove('open');
      }
    });
  }

  // 10. Mobile Screen Resize & Orientation Change Handlers
  window.addEventListener('resize', () => {
    if (overlay && overlay.isRunning) {
      overlay.render();
    }
  });

  window.addEventListener('orientationchange', () => {
    // Delay slightly to let browser viewport layout settle
    setTimeout(() => {
      if (overlay && overlay.isRunning) {
        overlay.render();
      }
    }, 250);
  });
});
