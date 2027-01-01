import React, { useEffect, useRef, useState } from 'react';
import WaveformVisualizer from './WaveformVisualizer.jsx';
import {
  MicIcon,
  StopIcon,
  CopyIcon,
  DownloadIcon,
  TrashIcon,
  AlertIcon,
  CheckIcon,
} from './Icons.jsx';
import { formatLanguageBadge } from '../config/languages.js';
import { downloadTextFile } from '../utils/exportTranscript.js';

function downsampleToInt16(float32, inputRate, targetRate = 16000) {
  if (inputRate === targetRate) {
    const out = new Int16Array(float32.length);
    for (let i = 0; i < float32.length; i += 1) {
      const clamped = Math.max(-1, Math.min(1, float32[i]));
      out[i] = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    }
    return out;
  }

  const ratio = inputRate / targetRate;
  const outLength = Math.max(1, Math.floor(float32.length / ratio));
  const out = new Int16Array(outLength);
  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = float32[idx] ?? 0;
    const s1 = float32[idx + 1] ?? s0;
    const clamped = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
    out[i] = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
  }
  return out;
}

export default function RealtimeTranscription({
  engine,
  mode,
  language,
  itn,
  script,
  onStartStream,
  onDownloadPack,
  onFallbackToBrowser,
}) {
  const [recording, setRecording] = useState(false);
  const [statusText, setStatusText] = useState('Click microphone to start live transcription');
  const [segments, setSegments] = useState([]);
  const [partialText, setPartialText] = useState('');
  const [detectedLanguage, setDetectedLanguage] = useState('');
  const [analyserNode, setAnalyserNode] = useState(null);
  const [error, setError] = useState('');
  const [disconnected, setDisconnected] = useState(false);
  const [promptState, setPromptState] = useState(null);
  const [packProgress, setPackProgress] = useState(null);
  const [copied, setCopied] = useState(false);

  const sessionRef = useRef(null);
  const audioCtxRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const captureNodeRef = useRef(null);
  const sourceNodeRef = useRef(null);
  const detectedLanguageRef = useRef('');
  const hadServerErrorRef = useRef(false);

  const cleanupAudio = async () => {
    if (captureNodeRef.current) {
      try {
        if (captureNodeRef.current.port) {
          captureNodeRef.current.port.postMessage({ type: 'flush' });
        }
        captureNodeRef.current.disconnect();
      } catch {
        // Ignore already disconnected node.
      }
      captureNodeRef.current = null;
    }

    if (sourceNodeRef.current) {
      try {
        sourceNodeRef.current.disconnect();
      } catch {
        // Ignore.
      }
      sourceNodeRef.current = null;
    }

    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }

    if (audioCtxRef.current) {
      try {
        await audioCtxRef.current.close();
      } catch {
        // Ignore.
      }
      audioCtxRef.current = null;
    }

    setAnalyserNode(null);
  };

  const stopRecording = async ({ sendStop = true } = {}) => {
    setRecording(false);
    await cleanupAudio();

    const session = sessionRef.current;
    sessionRef.current = null;
    if (session) {
      try {
        if (sendStop && typeof session.stop === 'function') {
          await session.stop();
        }
      } finally {
        if (typeof session.close === 'function') {
          session.close();
        }
      }
    }
    setStatusText('Session stopped');
  };

  useEffect(() => () => {
    void stopRecording({ sendStop: false });
  }, []);

  const prevEngineIdRef = useRef(engine?.id);
  useEffect(() => {
    if (prevEngineIdRef.current !== engine?.id) {
      prevEngineIdRef.current = engine?.id;
      if (sessionRef.current || recording) {
        void stopRecording({ sendStop: true });
      }
    }
  }, [engine?.id]);

  const startRecording = async () => {
    if (!engine) return;
    setError('');
    setDisconnected(false);
    setPromptState(null);
    setPartialText('');
    setDetectedLanguage('');
    detectedLanguageRef.current = '';
    hadServerErrorRef.current = false;
    setStatusText('Connecting…');

    let mediaStream;
    let audioCtx;
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          'Microphone capture requires a secure context (HTTPS or localhost) and getUserMedia support.'
        );
      }

      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
      mediaStreamRef.current = mediaStream;

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioCtx();
      audioCtxRef.current = audioCtx;

      const source = audioCtx.createMediaStreamSource(mediaStream);
      sourceNodeRef.current = source;

      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      setAnalyserNode(analyser);

      let sessionSegStart = 0;
      setSegments((prev) => {
        sessionSegStart = prev.length;
        return prev;
      });

      const session = await onStartStream({
        engine: engine.id,
        language,
        itn,
        script,
        onReset: () => {
          // Auto-detect switched language: the replayed session re-emits this recording's text.
          setSegments((prev) => prev.slice(0, sessionSegStart));
          setPartialText('');
        },
        onReady: (msg) => {
          setStatusText(
            msg?.detecting
              ? 'Listening · Detecting language…'
              : `Listening · ${msg?.realtime_mode || engine.realtime_mode || 'streaming'}`
          );
        },
        onLoading: (msg) => {
          setStatusText(
            msg?.message || 'Loading model weights… (first run may take 1–4 min)'
          );
        },
        onLanguageDetected: (lang) => {
          detectedLanguageRef.current = lang;
          setDetectedLanguage(lang);
        },
        onPartial: (msg) => {
          setPartialText(msg.text || '');
          if (msg.language) {
            detectedLanguageRef.current = msg.language;
            setDetectedLanguage(msg.language);
          }
        },
        onFinal: (msg) => {
          const text = String(msg.text || '').trim();
          const segmentLang = msg.language || detectedLanguageRef.current || '';
          if (text) {
            setSegments((prev) => [
              ...prev,
              {
                text,
                language: segmentLang,
                start: msg.start,
                end: msg.end,
              },
            ]);
          }
          setPartialText('');
          if (msg.language) {
            detectedLanguageRef.current = msg.language;
            setDetectedLanguage(msg.language);
          }
        },
        onNeedsDownload: (prompt) => {
          setPromptState(prompt);
          void stopRecording({ sendStop: false });
        },
        onNeedsLanguageChoice: (prompt) => {
          setPromptState(prompt);
          void stopRecording({ sendStop: false });
        },
        onError: (msg) => {
          hadServerErrorRef.current = true;
          setError(msg?.message || 'Real-time transcription error.');
        },
        onDone: () => {
          setPartialText('');
          setStatusText('Session completed');
        },
        onClose: (info) => {
          if (info?.unexpected) {
            if (!hadServerErrorRef.current) {
              setDisconnected(true);
              setError('Connection to the remote worker dropped unexpectedly.');
            }
            void stopRecording({ sendStop: false });
          }
        },
      });

      if (session?.status === 'needs_download' || session?.status === 'needs_language_choice') {
        await cleanupAudio();
        return;
      }

      sessionRef.current = session;

      const sendChunk = (arrayBuffer) => {
        if (sessionRef.current && typeof sessionRef.current.sendPcm === 'function') {
          sessionRef.current.sendPcm(arrayBuffer);
        }
      };

      if (audioCtx.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
        await audioCtx.audioWorklet.addModule('/pcm-worklet.js');
        const workletNode = new AudioWorkletNode(audioCtx, 'pcm-capture-processor');
        workletNode.port.onmessage = (event) => {
          if (event.data instanceof ArrayBuffer) {
            sendChunk(event.data);
          }
        };
        source.connect(workletNode);
        workletNode.connect(audioCtx.destination);
        captureNodeRef.current = workletNode;
      } else {
        // Fallback for browsers without AudioWorklet support
        const bufferSize = 4096;
        const scriptNode = audioCtx.createScriptProcessor(bufferSize, 1, 1);
        scriptNode.onaudioprocess = (event) => {
          const inputData = event.inputBuffer.getChannelData(0);
          const pcm = downsampleToInt16(inputData, audioCtx.sampleRate, 16000);
          sendChunk(pcm.buffer);
        };
        source.connect(scriptNode);
        scriptNode.connect(audioCtx.destination);
        captureNodeRef.current = scriptNode;
      }

      setRecording(true);
    } catch (err) {
      await cleanupAudio();
      setRecording(false);
      setStatusText('Ready');
      setError(err?.message || 'Unable to start real-time transcription.');
    }
  };

  const fullText = [
    ...segments.map((seg) => seg.text),
    partialText.trim(),
  ]
    .filter(Boolean)
    .join('\n');

  const handleCopy = async () => {
    if (!fullText) return;
    try {
      await navigator.clipboard.writeText(fullText);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setError('Clipboard copy failed.');
    }
  };

  const handleClear = () => {
    setSegments([]);
    setPartialText('');
    setDetectedLanguage('');
    detectedLanguageRef.current = '';
    setError('');
    setDisconnected(false);
  };

  const handleDownloadNeededPack = async () => {
    if (!promptState?.detectedLanguage || !onDownloadPack) return;
    try {
      await onDownloadPack(promptState.detectedLanguage, (p) => setPackProgress(p));
      setPromptState(null);
      setPackProgress(null);
    } catch (err) {
      setError(err?.message || 'Failed to download TinyASR model pack.');
    }
  };

  return (
    <section className="tab-panel" aria-label="Real-time Speech Transcription">
      <div className="mic-section">
        <button
          type="button"
          className={`mic-btn ${recording ? 'recording' : ''}`}
          onClick={() => (recording ? void stopRecording() : void startRecording())}
          aria-label={recording ? 'Stop microphone recording' : 'Start microphone recording'}
          aria-pressed={recording}
        >
          {recording ? <StopIcon size={34} /> : <MicIcon size={34} />}
        </button>

        <div className={`mic-status ${recording ? 'recording' : ''}`} role="status" aria-live="polite">
          <span className="mic-status-dot" aria-hidden="true" />
          <span>{statusText}</span>
          {detectedLanguage ? (
            <span className="lang-badge">
              {formatLanguageBadge(undefined, detectedLanguage)}
            </span>
          ) : null}
        </div>
      </div>

      <WaveformVisualizer analyserNode={analyserNode} isRecording={recording} />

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

      {promptState ? (
        <div className="prompt-card" role="status">
          <p className="prompt-title">
            {promptState.status === 'needs_download'
              ? 'Model Pack Required'
              : 'Language Selection Required'}
          </p>
          <p className="prompt-body">{promptState.message}</p>
          {promptState.status === 'needs_download' && onDownloadPack ? (
            <div className="prompt-actions">
              <button
                type="button"
                className="btn-secondary accent-btn"
                onClick={handleDownloadNeededPack}
              >
                <DownloadIcon />
                <span>
                  Download {promptState.pack?.file} (~{promptState.pack?.mb} MB)
                </span>
              </button>
            </div>
          ) : null}
        </div>
      ) : null}

      {disconnected && mode === 'worker' ? (
        <div className="fallback-banner" role="alert">
          <div>
            <strong>Remote worker disconnected.</strong> Continue offline using the built-in browser engine?
          </div>
          <button
            type="button"
            className="btn-secondary accent-btn"
            onClick={() => {
              setDisconnected(false);
              setError('');
              onFallbackToBrowser();
            }}
          >
            Switch to In-Browser TinyASR
          </button>
        </div>
      ) : null}

      {error ? (
        <div className="error-msg" role="alert">
          <AlertIcon />
          <span>{error}</span>
        </div>
      ) : null}

      <div className="realtime-results">
        <div className="result-header">
          <span className="result-label">Live Transcript</span>
          <div className="action-row">
            <button
              type="button"
              className="btn-secondary"
              onClick={handleCopy}
              disabled={!fullText}
            >
              {copied ? <CheckIcon /> : <CopyIcon />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={() => downloadTextFile('realtime-transcript.txt', fullText)}
              disabled={!fullText}
            >
              <DownloadIcon />
              <span>Download .txt</span>
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleClear}
              disabled={!fullText && !error}
            >
              <TrashIcon />
              <span>Clear</span>
            </button>
          </div>
        </div>

        <div className="realtime-text" aria-live="polite">
          {segments.length === 0 && !partialText ? (
            <p className="placeholder">
              Live speech captions will appear here as you speak…
            </p>
          ) : (
            <>
              {segments.map((seg, idx) => (
                <p key={`${idx}-${seg.text.slice(0, 12)}`} className="final-line">
                  <span className="final-text">{seg.text}</span>
                  {seg.language ? (
                    <span className="lang-badge inline-badge">
                      {formatLanguageBadge(undefined, seg.language)}
                    </span>
                  ) : null}
                </p>
              ))}
              {partialText ? <p className="partial-text">{partialText}</p> : null}
            </>
          )}
        </div>
      </div>
    </section>
  );
}
