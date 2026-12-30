import React, { useRef, useState } from 'react';
import {
  UploadFileIcon,
  FileAudioIcon,
  CopyIcon,
  DownloadIcon,
  TrashIcon,
  AlertIcon,
  CheckIcon,
} from './Icons.jsx';
import { formatLanguageBadge } from '../config/languages.js';
import { formatSrt, downloadTextFile } from '../utils/exportTranscript.js';

const ACCEPTED_AUDIO = '.wav,.mp3,.mp4,.flac,.ogg,.webm,.m4a,.aac,.wma,.pcm,audio/*';

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export default function FileTranscription({
  engine,
  mode,
  maxUploadMb = 95,
  language,
  itn,
  script,
  onTranscribe,
  onDownloadPack,
  onSelectLanguage,
  allowedLanguages = [],
}) {
  const inputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [jobState, setJobState] = useState(null);
  const [packProgress, setPackProgress] = useState(null);
  const [promptState, setPromptState] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);

  const effectiveLimitMb = mode === 'browser' ? 25 : maxUploadMb;

  const pickFile = (file) => {
    if (!file) return;
    setError('');
    setPromptState(null);
    setResult(null);
    setJobState(null);
    if (file.size > effectiveLimitMb * 1024 * 1024) {
      setSelectedFile(null);
      setError(
        `File (${formatBytes(file.size)}) exceeds the ${effectiveLimitMb} MB limit for ${
          mode === 'browser' ? 'in-browser TinyASR' : 'this worker'
        }.`
      );
      return;
    }
    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer?.files?.[0];
    pickFile(file);
  };

  const runTranscribe = async ({ autoDownload = false } = {}) => {
    if (!selectedFile || !engine) return;
    setLoading(true);
    setError('');
    setPromptState(null);
    setResult(null);
    setPackProgress(null);
    setJobState(mode === 'worker' ? { status: 'submitting' } : { status: 'preparing' });

    try {
      const outcome = await onTranscribe(
        selectedFile,
        {
          engine: engine.id,
          language,
          itn,
          script,
          autoDownload,
        },
        (progress) => {
          if (progress?.percent !== undefined && progress?.file) {
            setPackProgress(progress);
          } else if (progress?.status) {
            setJobState(progress);
          }
        }
      );

      if (outcome?.status === 'needs_download' || outcome?.status === 'needs_language_choice') {
        setPromptState(outcome);
        setJobState(null);
        return;
      }

      setResult(outcome);
      setJobState(null);
      setPackProgress(null);
    } catch (err) {
      setError(err?.message || 'Transcription failed.');
      setJobState(null);
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadAndRetry = async () => {
    if (!promptState?.detectedLanguage || !onDownloadPack) return;
    setLoading(true);
    setError('');
    try {
      await onDownloadPack(promptState.detectedLanguage, (p) => setPackProgress(p));
      setPromptState(null);
      setPackProgress(null);
      await runTranscribe({ autoDownload: false });
    } catch (err) {
      setError(err?.message || 'Model pack download failed.');
      setLoading(false);
    }
  };

  const handleCopy = async () => {
    if (!result?.text) return;
    try {
      await navigator.clipboard.writeText(result.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setError('Clipboard copy failed in this browser context.');
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setResult(null);
    setError('');
    setPromptState(null);
    setJobState(null);
    setPackProgress(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const baseName = (selectedFile?.name || 'transcript').replace(/\.[^.]+$/, '');
  const detectedLabel = result?.language_detected
    ? formatLanguageBadge(undefined, result.language_detected)
    : '';
  const hasSegments = Array.isArray(result?.segments) && result.segments.length > 0;

  return (
    <section className="tab-panel" aria-label="File Transcription">
      <div
        className={`drop-zone ${dragOver ? 'drag-over' : ''}`}
        role="button"
        tabIndex={0}
        aria-label="Upload audio file for transcription"
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <input
          ref={inputRef}
          data-testid="audio-file-input"
          type="file"
          accept={ACCEPTED_AUDIO}
          onChange={(e) => pickFile(e.target.files?.[0])}
        />
        <span className="drop-zone-icon" aria-hidden="true">
          <UploadFileIcon />
        </span>
        <p className="drop-zone-text">
          Drop an audio file here or click to browse
        </p>
        <p className="drop-zone-hint">
          WAV, MP3, MP4, FLAC, OGG, WebM, M4A, AAC, WMA, PCM · Max {effectiveLimitMb} MB
          {mode === 'browser' ? ' (approx. 10 min in-browser)' : ' (async job, timeout-safe)'}
        </p>
      </div>

      {selectedFile ? (
        <div className="file-info">
          <span className="file-info-icon" aria-hidden="true">
            <FileAudioIcon />
          </span>
          <div className="file-info-details">
            <p className="file-info-name">{selectedFile.name}</p>
            <p className="file-info-meta">{formatBytes(selectedFile.size)}</p>
          </div>
          <button
            type="button"
            className="file-remove-btn"
            onClick={handleClear}
            disabled={loading}
          >
            Remove
          </button>
        </div>
      ) : null}

      <button
        type="button"
        className="btn-primary"
        onClick={() => runTranscribe()}
        disabled={!selectedFile || !engine || loading}
      >
        {loading ? 'Transcribing…' : 'Transcribe Audio'}
      </button>

      {packProgress ? (
        <div className="progress-panel" role="status" aria-live="polite">
          <div className="progress-meta">
            <span>Downloading {packProgress.file}</span>
            <span>{packProgress.percent}%</span>
          </div>
          <div className="progress-track">
            <div
              className="progress-fill"
              style={{ width: `${Math.max(2, packProgress.percent || 0)}%` }}
            />
          </div>
        </div>
      ) : null}

      {jobState && loading ? (
        <div className="progress-panel" role="status" aria-live="polite">
          <div className="loading-bar">
            <div className="loading-bar-inner" />
          </div>
          <p className="loading-text">
            Job status: <strong>{jobState.status}</strong>
            {Number.isFinite(jobState.elapsed_sec)
              ? ` · ${jobState.elapsed_sec.toFixed(1)}s elapsed`
              : ''}
          </p>
        </div>
      ) : null}

      {promptState ? (
        <div className="prompt-card" role="status">
          <p className="prompt-title">
            {promptState.status === 'needs_download'
              ? 'Model Pack Required'
              : 'Language Selection Required'}
          </p>
          <p className="prompt-body">{promptState.message}</p>
          <div className="prompt-actions">
            {promptState.status === 'needs_download' && onDownloadPack ? (
              <button
                type="button"
                className="btn-secondary accent-btn"
                onClick={handleDownloadAndRetry}
                disabled={loading}
              >
                <DownloadIcon />
                <span>
                  Download {promptState.pack?.file} (~{promptState.pack?.mb} MB)
                </span>
              </button>
            ) : null}
            {allowedLanguages
              .filter((lang) => lang.code !== 'auto')
              .map((lang) => (
                <button
                  key={lang.code}
                  type="button"
                  className="btn-secondary"
                  onClick={() => {
                    onSelectLanguage(lang.code);
                    setPromptState(null);
                  }}
                >
                  Use {lang.nativeLabel}
                </button>
              ))}
          </div>
        </div>
      ) : null}

      {error ? (
        <div className="error-msg" role="alert">
          <AlertIcon />
          <span>{error}</span>
        </div>
      ) : null}

      {result ? (
        <div className="result-area">
          <div className="result-header">
            <div className="result-meta-group">
              <span className="result-label">Transcript</span>
              {detectedLabel ? (
                <span className="lang-badge">{detectedLabel}</span>
              ) : null}
              {Number.isFinite(result.processing_sec) || Number.isFinite(result.duration_sec) ? (
                <span className="metric-pill">
                  {Number.isFinite(result.processing_sec)
                    ? `${result.processing_sec.toFixed(2)}s`
                    : '—'}
                  {' / '}
                  {Number.isFinite(result.duration_sec)
                    ? `${result.duration_sec.toFixed(1)}s audio`
                    : '—'}
                </span>
              ) : null}
            </div>

            <div className="action-row">
              <button type="button" className="btn-secondary" onClick={handleCopy}>
                {copied ? <CheckIcon /> : <CopyIcon />}
                <span>{copied ? 'Copied' : 'Copy'}</span>
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => downloadTextFile(`${baseName}.txt`, result.text || '')}
              >
                <DownloadIcon />
                <span>Download .txt</span>
              </button>
              {hasSegments ? (
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() =>
                    downloadTextFile(
                      `${baseName}.srt`,
                      formatSrt(result.segments),
                      'application/x-subrip;charset=utf-8'
                    )
                  }
                >
                  <DownloadIcon />
                  <span>Download .srt</span>
                </button>
              ) : null}
              <button type="button" className="btn-secondary" onClick={handleClear}>
                <TrashIcon />
                <span>Clear</span>
              </button>
            </div>
          </div>

          <div className={`result-text ${result.text ? '' : 'empty'}`}>
            {result.text || 'No speech detected in this audio file.'}
          </div>
        </div>
      ) : null}
    </section>
  );
}
