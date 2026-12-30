import React, { useEffect, useState } from 'react';
import { CloseIcon, AlertIcon, CheckIcon } from './Icons.jsx';
import { isValidWorkerUrl } from '../engines/remoteWorker.js';
import { TINYASR_PACKS, TINYLID_PACK, TINYASR_VAD_PACK } from '../engines/tinyasrWasm.js';

export const LOCAL_WORKER_URL = 'http://localhost:8000';

export default function ServerSettingsDrawer({
  isOpen,
  onClose,
  mode,
  customWorkerUrl,
  token,
  assetBase,
  isIsolated,
  connecting,
  connectionError,
  connectionSuccess,
  onSelectBrowser,
  onTestAndConnect,
}) {
  const [draftMode, setDraftMode] = useState(mode || 'browser');
  const [draftUrl, setDraftUrl] = useState(customWorkerUrl || LOCAL_WORKER_URL);
  const [draftToken, setDraftToken] = useState(token || '');
  const [localError, setLocalError] = useState('');

  useEffect(() => {
    if (isOpen) {
      setDraftMode(mode || 'browser');
      setDraftUrl(
        mode === 'local'
          ? LOCAL_WORKER_URL
          : customWorkerUrl || LOCAL_WORKER_URL
      );
      setDraftToken(token || '');
      setLocalError('');
    }
  }, [isOpen, mode, customWorkerUrl, token]);

  useEffect(() => {
    if (!isOpen) return undefined;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleModePick = (nextMode) => {
    setDraftMode(nextMode);
    setLocalError('');
    if (nextMode === 'local') {
      setDraftUrl(LOCAL_WORKER_URL);
    } else if (nextMode === 'custom' && draftUrl === LOCAL_WORKER_URL && customWorkerUrl) {
      setDraftUrl(customWorkerUrl);
    }
  };

  const handleConnect = async (e) => {
    e.preventDefault();
    setLocalError('');
    if (draftMode === 'browser') {
      onSelectBrowser();
      onClose();
      return;
    }

    const targetUrl = draftMode === 'local' ? LOCAL_WORKER_URL : draftUrl.trim();
    if (!isValidWorkerUrl(targetUrl)) {
      setLocalError('Enter a valid http:// or https:// worker URL.');
      return;
    }

    await onTestAndConnect({
      mode: draftMode,
      url: targetUrl,
      token: draftToken.trim(),
    });
  };

  const displayError = localError || connectionError;

  return (
    <div
      className="drawer-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <aside
        className="drawer-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-drawer-title"
      >
        <div className="drawer-header">
          <div>
            <h2 id="settings-drawer-title" className="drawer-title">
              Server &amp; Model Settings
            </h2>
            <p className="drawer-subtitle">
              Run in-browser for zero-cost offline demo or connect a Colab / local FastAPI worker.
            </p>
          </div>
          <button
            type="button"
            className="btn-icon"
            onClick={onClose}
            aria-label="Close settings"
          >
            <CloseIcon />
          </button>
        </div>

        <form className="drawer-body" onSubmit={handleConnect}>
          <div className="mode-grid" role="group" aria-label="Execution target">
            <button
              type="button"
              className={`mode-card ${draftMode === 'browser' ? 'active' : ''}`}
              onClick={() => handleModePick('browser')}
            >
              <span className="mode-card-title">Built-in Browser</span>
              <span className="mode-card-desc">TinyASR WASM · Always-on, $0</span>
            </button>

            <button
              type="button"
              className={`mode-card ${draftMode === 'local' ? 'active' : ''}`}
              onClick={() => handleModePick('local')}
            >
              <span className="mode-card-title">Local Worker</span>
              <span className="mode-card-desc">{LOCAL_WORKER_URL}</span>
            </button>

            <button
              type="button"
              className={`mode-card ${draftMode === 'custom' ? 'active' : ''}`}
              onClick={() => handleModePick('custom')}
            >
              <span className="mode-card-title">Custom / Colab URL</span>
              <span className="mode-card-desc">HTTPS tunnel or LAN host</span>
            </button>
          </div>

          {draftMode !== 'browser' ? (
            <div className="settings-fields">
              <div className="control-field">
                <label className="control-label" htmlFor="worker-url-input">
                  Worker Base URL
                </label>
                <input
                  id="worker-url-input"
                  className="text-input"
                  type="url"
                  value={draftUrl}
                  onChange={(e) => setDraftUrl(e.target.value)}
                  placeholder="https://example.trycloudflare.com"
                  readOnly={draftMode === 'local'}
                  required
                />
              </div>

              <div className="control-field">
                <label className="control-label" htmlFor="worker-token-input">
                  Bearer Token (optional)
                </label>
                <input
                  id="worker-token-input"
                  className="text-input"
                  type="password"
                  value={draftToken}
                  onChange={(e) => setDraftToken(e.target.value)}
                  placeholder="Paste WORKER_API_TOKEN if enabled"
                  autoComplete="off"
                />
                <p className="field-hint">
                  Stored in sessionStorage only — cleared automatically when this tab closes.
                </p>
              </div>
            </div>
          ) : (
            <div className="browser-info-box">
              <p className="browser-info-title">TinyASR WASM Runtime</p>
              <p className="field-hint">
                Asset base: <code>{assetBase}</code>
              </p>
              <p className="field-hint">
                Threading:{' '}
                <strong>
                  {isIsolated ? 'Multi-threaded (SharedArrayBuffer)' : 'Single-threaded fallback'}
                </strong>
              </p>
              <ul className="pack-list">
                {Object.entries(TINYASR_PACKS).map(([code, info]) => (
                  <li key={code}>
                    <span>{code}</span>
                    <code>{info.file}</code>
                    <span>~{info.mb} MB</span>
                  </li>
                ))}
                <li>
                  <span>LID</span>
                  <code>{TINYLID_PACK.file}</code>
                  <span>~{TINYLID_PACK.mb} MB</span>
                </li>
                <li>
                  <span>VAD</span>
                  <code>{TINYASR_VAD_PACK.file}</code>
                  <span>~{TINYASR_VAD_PACK.mb} MB</span>
                </li>
              </ul>
            </div>
          )}

          {displayError ? (
            <div className="error-msg" role="alert">
              <AlertIcon />
              <span>{displayError}</span>
            </div>
          ) : null}

          {connectionSuccess ? (
            <div className="success-msg" role="status">
              <CheckIcon />
              <span>{connectionSuccess}</span>
            </div>
          ) : null}

          <div className="drawer-footer">
            <button type="button" className="btn-secondary" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="btn-primary inline-btn" disabled={connecting}>
              {draftMode === 'browser'
                ? 'Use Built-in Browser'
                : connecting
                  ? 'Testing Connection…'
                  : 'Test & Connect'}
            </button>
          </div>
        </form>
      </aside>
    </div>
  );
}
