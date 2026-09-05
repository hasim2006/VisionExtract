/**
 * Clipboard operations manager for text, labels, and cropped object images.
 * Adheres strictly to browser security constraints and provides graceful fallbacks.
 */

class ClipboardManager {
  constructor(showToastFn) {
    this.showToast = showToastFn || console.log;
  }

  /**
   * Copy plain text or object label to clipboard.
   */
  async copyText(text, btnElement = null, successLabel = 'Copied!') {
    if (!text || text.trim() === '') {
      this.showToast('Nothing to copy', 'error');
      return false;
    }

    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        // Fallback for non-secure contexts
        const textarea = document.createElement('textarea');
        textarea.value = text;
        textarea.style.position = 'fixed';
        textarea.style.opacity = '0';
        document.body.appendChild(textarea);
        textarea.select();
        const successful = document.execCommand('copy');
        document.body.removeChild(textarea);
        if (!successful) throw new Error('Legacy copy execCommand failed');
      }

      this._triggerBtnSuccess(btnElement, successLabel);
      this.showToast(`Copied "${text.length > 25 ? text.slice(0, 22) + '...' : text}"`, 'success');
      return true;
    } catch (err) {
      console.warn('Clipboard writeText failed:', err);
      let errMsg = 'Clipboard copy failed.';
      if (err.name === 'NotAllowedError') {
        errMsg = 'Clipboard permission denied by browser.';
      }
      this.showToast(errMsg, 'error');
      return false;
    }
  }

  /**
   * Copy an object visual crop directly to clipboard as PNG image.
   * If Clipboard API rejects (e.g., NotAllowedError), triggers download fallback.
   */
  async copyImageCrop(cropCanvas, label = 'object', btnElement = null) {
    if (!cropCanvas || cropCanvas.width === 0 || cropCanvas.height === 0) {
      this.showToast('No valid image crop available to copy', 'error');
      return false;
    }

    // Convert canvas to PNG blob
    const blob = await new Promise((resolve) => {
      cropCanvas.toBlob((b) => resolve(b), 'image/png');
    });

    if (!blob) {
      this.showToast('Failed to encode cropped image', 'error');
      return false;
    }

    // Check modern ClipboardItem support
    const hasClipboardItem = typeof ClipboardItem !== 'undefined' && navigator.clipboard && navigator.clipboard.write;

    if (hasClipboardItem) {
      try {
        const item = new ClipboardItem({ 'image/png': blob });
        await navigator.clipboard.write([item]);
        this._triggerBtnSuccess(btnElement, 'Image Copied!');
        this.showToast(`Copied ${label} image to clipboard!`, 'success');
        return true;
      } catch (err) {
        console.warn('navigator.clipboard.write image rejected:', err);
        // Do NOT pretend clipboard succeeded; explain and trigger download fallback
        this.showToast('Clipboard image write restricted by browser. Downloading crop instead...', 'info');
        this._downloadBlob(blob, `${label}_crop.png`);
        return false;
      }
    } else {
      // Graceful fallback for browsers without image clipboard support
      this.showToast('Image clipboard write unsupported in this browser. Downloading crop...', 'info');
      this._downloadBlob(blob, `${label}_crop.png`);
      return false;
    }
  }

  _triggerBtnSuccess(btnElement, text) {
    if (!btnElement) return;
    const originalText = btnElement.innerHTML;
    btnElement.classList.add('copied');
    btnElement.innerHTML = `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3"><polyline points="20 6 9 17 4 12"></polyline></svg> ${text}`;
    setTimeout(() => {
      btnElement.classList.remove('copied');
      btnElement.innerHTML = originalText;
    }, 1500);
  }

  _downloadBlob(blob, filename) {
    try {
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 2000);
    } catch (e) {
      console.error('Error downloading image fallback:', e);
    }
  }
}
