import React, { useEffect, useMemo, useRef, useState } from 'react';
import HeaderBar from './components/HeaderBar.jsx';
import LanguageSelect from './components/LanguageSelect.jsx';
import ServerSettingsDrawer, { LOCAL_WORKER_URL } from './components/ServerSettingsDrawer.jsx';
import FileTranscription from './components/FileTranscription.jsx';
import RealtimeTranscription from './components/RealtimeTranscription.jsx';
import { AlertIcon, FileAudioIcon, MicIcon } from './components/Icons.jsx';
import {
  defaultLanguageRegistry,
  filterLanguagesForEngine,
  resolveFallbackLanguage,
  formatLanguageBadge,
} from './config/languages.js';
import {
  createRemoteWorkerClient,
  isValidWorkerUrl,
} from './engines/remoteWorker.js';
import {
  createTinyAsrWasmClient,
  getDefaultAssetBase,
  isCrossOriginIsolated,
} from './engines/tinyasrWasm.js';
import './App.css';

const STORAGE_WORKER_URL = 'omniasr.workerUrl';
const STORAGE_WORKER_MODE = 'omniasr.workerMode';
const SESSION_WORKER_TOKEN = 'omniasr.workerToken';

const LATENCY_LABELS = {
  'native-streaming': 'Streaming',
  '2pass': '2-Pass',
  'vad-chunked': 'VAD-Chunked',
};

const FAMILY_GROUP_LABELS = {
  browser: 'In-Browser',
  funasr: 'FunASR',
  whisper: 'Whisper',
  tinyasr: 'TinyASR',
  custom: 'Custom',
};

function groupEngines(engines) {
  const buckets = {
    'In-Browser': [],
    FunASR: [],
    Whisper: [],
    TinyASR: [],
    Custom: [],
  };

  for (const engine of engines) {
    if (engine.id === 'tinyasr-wasm') {
      buckets['In-Browser'].push(engine);
      continue;
    }
    const label = FAMILY_GROUP_LABELS[(engine.family || '').toLowerCase()] || 'Custom';
    buckets[label].push(engine);
  }

  return Object.entries(buckets).filter(([, list]) => list.length > 0);
}

function readStorage(storage, key) {
  try {
    return storage.getItem(key) || '';
  } catch {
    return '';
  }
}

function writeStorage(storage, key, value) {
  try {
    if (value) storage.setItem(key, value);
    else storage.removeItem(key);
  } catch {
    // Ignore storage access errors in restricted contexts.
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState('file');
  const [settingsOpen, setSettingsOpen] = useState(false);

  const [mode, setMode] = useState('browser');
  const [statusKind, setStatusKind] = useState('browser');
  const [deviceLabel, setDeviceLabel] = useState('');
  const [customWorkerUrl, setCustomWorkerUrl] = useState(() =>
    readStorage(window.localStorage, STORAGE_WORKER_URL)
  );
  const [activeWorkerUrl, setActiveWorkerUrl] = useState('');
  const [token, setToken] = useState(() =>
    readStorage(window.sessionStorage, SESSION_WORKER_TOKEN)
  );
  const [pendingQueryWorker, setPendingQueryWorker] = useState('');

  const [workerEngines, setWorkerEngines] = useState([]);
  const [openccAvailable, setOpenccAvailable] = useState(false);
  const [maxUploadMb, setMaxUploadMb] = useState(95);

  const [connecting, setConnecting] = useState(false);
  const [connectionError, setConnectionError] = useState('');
  const [connectionSuccess, setConnectionSuccess] = useState('');

  const tinyAsrRef = useRef(null);
  if (!tinyAsrRef.current) {
    tinyAsrRef.current = createTinyAsrWasmClient({
      languageRegistry: defaultLanguageRegistry,
    });
  }

  const browserEngine = useMemo(() => tinyAsrRef.current.describe(), []);

  const allEngines = useMemo(() => {
    if (mode === 'worker' && workerEngines.length > 0) {
      return [...workerEngines, browserEngine];
    }
    return [browserEngine];
  }, [mode, workerEngines, browserEngine]);

  const [selectedEngineId, setSelectedEngineId] = useState(browserEngine.id);
  const selectedEngine = useMemo(
    () => allEngines.find((eng) => eng.id === selectedEngineId) || allEngines[0],
    [allEngines, selectedEngineId]
  );

  const allowedLanguages = useMemo(
    () => filterLanguagesForEngine(defaultLanguageRegistry, selectedEngine),
    [selectedEngine]
  );

  const [language, setLanguage] = useState(() => {
    const initial = filterLanguagesForEngine(defaultLanguageRegistry, browserEngine);
    return initial.some((l) => l.code === 'auto') ? 'auto' : initial[0]?.code || '';
  });
  const [languageNotice, setLanguageNotice] = useState('');
  const [itn, setItn] = useState(true);
  const [script, setScript] = useState('raw');

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const paramUrl = params.get('worker');
    if (paramUrl && isValidWorkerUrl(paramUrl)) {
      setPendingQueryWorker(paramUrl.trim());
    }
  }, []);

  useEffect(() => () => {
    tinyAsrRef.current?.dispose();
  }, []);

  const workerClient = useMemo(() => {
    if (!activeWorkerUrl) return null;
    return createRemoteWorkerClient({
      baseUrl: activeWorkerUrl,
      getToken: () => token,
    });
  }, [activeWorkerUrl, token]);

  const syncLanguageForEngine = (nextEngine, currentLang) => {
    const nextAllowed = filterLanguagesForEngine(defaultLanguageRegistry, nextEngine);
    const fallback = resolveFallbackLanguage(currentLang, nextAllowed);
    setLanguage(fallback.code);
    if (fallback.changed) {
      const label = formatLanguageBadge(defaultLanguageRegistry, fallback.code);
      setLanguageNotice(
        `Previous language is not supported by ${nextEngine.name}; switched to ${label}.`
      );
    } else {
      setLanguageNotice('');
    }
  };

  const handleEngineChange = (nextId) => {
    const nextEngine = allEngines.find((eng) => eng.id === nextId);
    if (!nextEngine || nextEngine.available === false) return;
    setSelectedEngineId(nextId);
    syncLanguageForEngine(nextEngine, language);
  };

  const switchToBrowserFallback = (fallbackStatus = 'browser') => {
    setMode('browser');
    setStatusKind(fallbackStatus);
    setDeviceLabel('');
    setActiveWorkerUrl('');
    setWorkerEngines([]);
    setOpenccAvailable(false);
    setScript('raw');
    setSelectedEngineId(browserEngine.id);
    syncLanguageForEngine(browserEngine, language);
    writeStorage(window.localStorage, STORAGE_WORKER_MODE, 'browser');
  };

  const connectWorker = async ({ mode: nextMode, url, token: nextToken }) => {
    setConnecting(true);
    setConnectionError('');
    setConnectionSuccess('');
    setStatusKind('connecting');

    try {
      const client = createRemoteWorkerClient({
        baseUrl: url,
        getToken: () => nextToken,
      });

      const [healthData, capData] = await Promise.all([
        client.health(),
        client.capabilities(),
      ]);

      const engines = Array.isArray(capData.engines) ? capData.engines : [];
      const hasOpencc = Boolean(capData.opencc_available ?? healthData.opencc_available);

      if (nextMode === 'custom') {
        setCustomWorkerUrl(url);
        writeStorage(window.localStorage, STORAGE_WORKER_URL, url);
      }
      writeStorage(window.localStorage, STORAGE_WORKER_MODE, nextMode);
      setToken(nextToken);
      writeStorage(window.sessionStorage, SESSION_WORKER_TOKEN, nextToken);

      setActiveWorkerUrl(url);
      setMode('worker');
      setStatusKind('connected');
      setDeviceLabel(healthData.device || '');
      setWorkerEngines(engines);
      setOpenccAvailable(hasOpencc);
      setMaxUploadMb(Number(capData.max_upload_mb) || 95);
      if (!hasOpencc) setScript('raw');

      const preferred =
        engines.find((e) => e.id === capData.default_engine && e.available !== false) ||
        engines.find((e) => e.available !== false) ||
        browserEngine;

      setSelectedEngineId(preferred.id);
      syncLanguageForEngine(preferred, language);
      setConnectionSuccess(
        `Connected (${healthData.device || 'ready'}) · ${engines.length} engine${engines.length === 1 ? '' : 's'} reported`
      );
      setPendingQueryWorker('');
      setSettingsOpen(false);
    } catch (err) {
      setConnectionError(err?.message || 'Could not reach worker.');
      setStatusKind(mode === 'worker' ? 'connected' : 'fallback');
    } finally {
      setConnecting(false);
    }
  };

  const handleFileTranscribe = async (file, opts, onProgress) => {
    if (selectedEngine.id === 'tinyasr-wasm' || mode === 'browser' || !workerClient) {
      return tinyAsrRef.current.transcribeFile(
        file,
        { language: opts.language, itn: opts.itn, autoDownload: opts.autoDownload },
        onProgress
      );
    }
    return workerClient.transcribeFile(file, opts, onProgress);
  };

  const handleStartStream = async (opts) => {
    if (selectedEngine.id === 'tinyasr-wasm' || mode === 'browser' || !workerClient) {
      return tinyAsrRef.current.startStream(opts);
    }
    return workerClient.openRealtimeStream(opts);
  };

  const handleDownloadPack = (lang, onProgress) =>
    tinyAsrRef.current.ensurePack(lang, onProgress);

  const groupedEngines = useMemo(() => groupEngines(allEngines), [allEngines]);
  const latencyBadge = LATENCY_LABELS[selectedEngine?.realtime_mode] || '';
  const usingBrowserEngine = selectedEngine?.id === 'tinyasr-wasm';
  const effectiveOpencc = !usingBrowserEngine && openccAvailable;

  return (
    <div className="app">
      <HeaderBar
        statusKind={statusKind}
        deviceLabel={deviceLabel}
        onOpenSettings={() => {
          setConnectionError('');
          setConnectionSuccess('');
          setSettingsOpen(true);
        }}
      />

      {pendingQueryWorker ? (
        <div className="confirm-banner" role="region" aria-label="Worker link confirmation">
          <AlertIcon />
          <span>
            Connect to worker from link: <code>{pendingQueryWorker}</code>?
          </span>
          <div className="confirm-banner-actions">
            <button
              type="button"
              className="btn-secondary accent-btn"
              onClick={() =>
                void connectWorker({
                  mode: 'custom',
                  url: pendingQueryWorker,
                  token,
                })
              }
              disabled={connecting}
            >
              Connect
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => setPendingQueryWorker('')}
            >
              Dismiss
            </button>
          </div>
        </div>
      ) : null}

      <main className="main-content">
        <section className="control-strip" aria-label="ASR Controls">
          <div className="control-field engine-field">
            <div className="label-row">
              <label className="control-label" htmlFor="engine-select">
                Engine
              </label>
              {latencyBadge ? (
                <span className={`latency-badge mode-${selectedEngine.realtime_mode}`}>
                  {latencyBadge}
                </span>
              ) : null}
            </div>
            <select
              id="engine-select"
              className="control-select"
              value={selectedEngine?.id || ''}
              onChange={(e) => handleEngineChange(e.target.value)}
            >
              {groupedEngines.map(([groupName, list]) => (
                <optgroup key={groupName} label={groupName}>
                  {list.map((eng) => {
                    const unavailable = eng.available === false;
                    return (
                      <option
                        key={eng.id}
                        value={eng.id}
                        disabled={unavailable}
                        title={unavailable ? eng.reason || 'Unavailable' : eng.name}
                      >
                        {eng.name}
                        {unavailable ? ` — unavailable (${eng.reason || 'missing dependency'})` : ''}
                      </option>
                    );
                  })}
                </optgroup>
              ))}
            </select>
          </div>

          <LanguageSelect
            languages={allowedLanguages}
            value={language}
            onChange={(nextLang) => {
              setLanguage(nextLang);
              setLanguageNotice('');
            }}
            notice={languageNotice}
          />

          <div className="control-field">
            <label className="control-label" htmlFor="script-select">
              Script
            </label>
            <select
              id="script-select"
              className="control-select"
              value={effectiveOpencc ? script : 'raw'}
              onChange={(e) => setScript(e.target.value)}
              title={
                effectiveOpencc
                  ? 'Optional OpenCC script conversion'
                  : 'Connect a worker with OpenCC enabled to convert scripts'
              }
            >
              <option value="raw">As-is</option>
              <option value="traditional" disabled={!effectiveOpencc}>
                Traditional
              </option>
              <option value="simplified" disabled={!effectiveOpencc}>
                Simplified
              </option>
            </select>
          </div>

          <div className="control-field toggle-field">
            <span className="control-label" id="itn-label">
              ITN / Punctuation
            </span>
            <label className="toggle-pill" aria-labelledby="itn-label">
              <input
                type="checkbox"
                checked={itn}
                onChange={(e) => setItn(e.target.checked)}
              />
              <span className="toggle-track" aria-hidden="true">
                <span className="toggle-thumb" />
              </span>
              <span className="toggle-text">{itn ? 'ON' : 'OFF'}</span>
            </label>
          </div>
        </section>

        <nav className="tab-nav" aria-label="Transcription modes" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'file'}
            className={`tab-btn ${activeTab === 'file' ? 'active' : ''}`}
            onClick={() => setActiveTab('file')}
          >
            <FileAudioIcon size={18} />
            <span>File Transcription</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'realtime'}
            className={`tab-btn ${activeTab === 'realtime' ? 'active' : ''}`}
            onClick={() => setActiveTab('realtime')}
          >
            <MicIcon size={18} />
            <span>Real-time Speech</span>
          </button>
        </nav>

        <div className="glass-card" role="tabpanel">
          {activeTab === 'file' ? (
            <FileTranscription
              engine={selectedEngine}
              mode={usingBrowserEngine ? 'browser' : 'worker'}
              maxUploadMb={maxUploadMb}
              language={language}
              itn={itn}
              script={effectiveOpencc ? script : 'raw'}
              onTranscribe={handleFileTranscribe}
              onDownloadPack={handleDownloadPack}
              onSelectLanguage={(nextLang) => {
                setLanguage(nextLang);
                setLanguageNotice('');
              }}
              allowedLanguages={allowedLanguages}
            />
          ) : (
            <RealtimeTranscription
              engine={selectedEngine}
              mode={usingBrowserEngine ? 'browser' : 'worker'}
              language={language}
              itn={itn}
              script={effectiveOpencc ? script : 'raw'}
              onStartStream={handleStartStream}
              onDownloadPack={handleDownloadPack}
              onFallbackToBrowser={() => switchToBrowserFallback('fallback')}
            />
          )}
        </div>
      </main>

      <ServerSettingsDrawer
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        mode={mode}
        customWorkerUrl={customWorkerUrl || LOCAL_WORKER_URL}
        token={token}
        assetBase={getDefaultAssetBase()}
        isIsolated={isCrossOriginIsolated()}
        connecting={connecting}
        connectionError={connectionError}
        connectionSuccess={connectionSuccess}
        onSelectBrowser={() => switchToBrowserFallback('browser')}
        onTestAndConnect={connectWorker}
      />
    </div>
  );
}
