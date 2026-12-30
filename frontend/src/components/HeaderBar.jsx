import React from 'react';
import { LogoWaveIcon, SettingsIcon } from './Icons.jsx';

export default function HeaderBar({
  statusKind = 'browser',
  deviceLabel = '',
  onOpenSettings,
}) {
  let statusText = 'In-Browser (Offline Ready)';
  let dotClass = 'status-dot browser';

  if (statusKind === 'connected') {
    statusText = deviceLabel
      ? `Worker Connected · ${deviceLabel}`
      : 'Worker Connected';
    dotClass = 'status-dot connected';
  } else if (statusKind === 'fallback') {
    statusText = 'Worker Offline (using Browser Demo)';
    dotClass = 'status-dot fallback';
  } else if (statusKind === 'connecting') {
    statusText = 'Connecting to Worker…';
    dotClass = 'status-dot connecting';
  }

  return (
    <header className="header">
      <div className="header-brand">
        <div className="header-logo" aria-hidden="true">
          <LogoWaveIcon />
        </div>
        <div>
          <h1 className="header-title">OmniASR Demo</h1>
          <p className="header-subtitle">Multilingual Pluggable Speech-to-Text</p>
        </div>
      </div>

      <div className="header-actions">
        <div className="header-status" role="status" aria-live="polite">
          <span className={dotClass} aria-hidden="true" />
          <span>{statusText}</span>
        </div>

        <button
          type="button"
          className="btn-settings"
          onClick={onOpenSettings}
          aria-label="Server & Model Settings"
        >
          <SettingsIcon size={16} />
          <span className="btn-settings-label">Server Settings</span>
        </button>
      </div>
    </header>
  );
}
