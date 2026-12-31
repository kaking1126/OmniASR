/**
 * Dedicated Web Worker bridge for TinyASR WASM (Apache-2.0, dkaraush/tinyasr).
 *
 * Loads `tinyasr.js` / `tinyasr.wasm` from the configured `assetBase` and NEVER
 * returns fake transcripts when the compiled WASM assets are not staged.
 */

let assetBase = '/tinyasr/';
let wasmBase = '/tinyasr/';
let threaded = false;
let runtime = null;
let activeStream = null;
let messageQueue = Promise.resolve();
let loadedLanguage = null;

function normalizeBase(url) {
  const value = (url || '/tinyasr/').trim();
  return value.endsWith('/') ? value : `${value}/`;
}

function postError(requestId, errorCode, message) {
  self.postMessage({
    type: 'error',
    requestId,
    error_code: errorCode,
    message,
  });
}

async function ensureRuntime(requestId) {
  if (runtime) return runtime;

  const loaderUrl = `${wasmBase}tinyasr.js`;
  const wasmUrl = `${wasmBase}tinyasr.wasm`;

  let wasmCheck;
  try {
    wasmCheck = await fetch(wasmUrl, { method: 'HEAD' });
  } catch (err) {
    postError(
      requestId,
      'WASM_ASSETS_MISSING',
      `TinyASR WASM binary not reachable at ${wasmUrl}. Stage the Apache-2.0 web assets or set VITE_TINYASR_ASSET_BASE. (${err?.message || 'network error'})`
    );
    return null;
  }

  if (!wasmCheck || !wasmCheck.ok) {
    postError(
      requestId,
      'WASM_ASSETS_MISSING',
      `TinyASR WASM binary not found at ${wasmUrl} (HTTP ${wasmCheck?.status || 'ERR'}). See public/tinyasr/README.md to stage assets or set VITE_TINYASR_ASSET_BASE.`
    );
    return null;
  }

  try {
    const mod = await import(/* @vite-ignore */ loaderUrl);
    if (typeof mod.default === 'function') {
      await mod.default(wasmUrl);
    } else if (typeof mod.init === 'function') {
      await mod.init({ wasmUrl, threaded });
    }
    runtime = mod;
    return runtime;
  } catch (err) {
    postError(
      requestId,
      'WASM_LOAD_FAILED',
      `Failed to initialize TinyASR WASM loader from ${loaderUrl}: ${err?.message || String(err)}`
    );
    return null;
  }
}

self.onmessage = (event) => {
  messageQueue = messageQueue.then(() => handleMessage(event)).catch(() => {});
};

async function handleMessage(event) {
  const msg = event.data || {};
  const { type, requestId } = msg;

  try {
    if (type === 'init') {
      assetBase = normalizeBase(msg.assetBase);
      wasmBase = normalizeBase(msg.wasmBase || '/tinyasr/');
      threaded = Boolean(msg.threaded && self.crossOriginIsolated);
      self.postMessage({
        type: 'ready',
        requestId,
        threaded,
        crossOriginIsolated: Boolean(self.crossOriginIsolated),
        assetBase,
        wasmBase,
      });
      return;
    }

    const mod = await ensureRuntime(requestId);
    if (!mod) return;

    if (type === 'detect_language') {
      if (typeof mod.detectLanguage !== 'function') {
        postError(
          requestId,
          'LID_UNSUPPORTED',
          'Loaded TinyASR WASM module does not export detectLanguage(). Select a language explicitly.'
        );
        return;
      }
      const detected = await mod.detectLanguage(msg.samples, {
        lidBytes: msg.lidBytes,
        vadBytes: msg.vadBytes,
        candidates: msg.candidates || 'zh,yue,en',
        minSpeechSec: msg.minSpeechSec || 0,
        yueBias: msg.yueBias || 1.0,
        sampleRate: msg.sampleRate || 16000,
      });
      const info = typeof detected === 'string' ? { lang: detected, p: detected ? 1 : 0 } : detected;
      self.postMessage({
        type: 'language_detected',
        requestId,
        detectedLanguage: info.lang || '',
        probability: info.p || 0,
        probs: info.probs || {},
        speechSec: info.speechSec ?? 0,
      });
      return;
    }

    if (type === 'stream_replay') {
      // Auto-detect switched language: drop the old session, replay the audio so far into a new one.
      if (activeStream && typeof activeStream.close === 'function') {
        await activeStream.close();
      }
      activeStream = await mod.createStream({
        language: msg.language,
        packBytes: msg.packBytes,
        vadBytes: msg.vadBytes,
        sampleRate: msg.sampleRate || 16000,
        itn: msg.itn !== false,
      });
      loadedLanguage = msg.language;
      self.postMessage({ type: 'reset', language: loadedLanguage });
      for (const chunk of msg.chunks || []) {
        const events = await activeStream.push(chunk);
        for (const ev of events || []) self.postMessage(ev);
      }
      self.postMessage({
        type: 'stream_ready',
        requestId,
        language: loadedLanguage,
        realtime_mode: 'native-streaming',
        threaded,
      });
      return;
    }

    if (type === 'load_pack') {
      if (typeof mod.loadModel === 'function') {
        await mod.loadModel(msg.packBytes, {
          language: msg.language,
          vadBytes: msg.vadBytes,
          threaded,
        });
      }
      loadedLanguage = msg.language;
      self.postMessage({ type: 'pack_loaded', requestId, language: loadedLanguage });
      return;
    }

    if (type === 'transcribe') {
      if (typeof mod.transcribe !== 'function') {
        postError(
          requestId,
          'WASM_API_MISMATCH',
          'Loaded TinyASR WASM module does not export transcribe().'
        );
        return;
      }
      const result = await mod.transcribe(msg.samples, {
        language: msg.language,
        packBytes: msg.packBytes,
        vadBytes: msg.vadBytes,
        sampleRate: msg.sampleRate || 16000,
        itn: msg.itn !== false,
      });
      self.postMessage({
        type: 'result',
        requestId,
        text: result?.text || '',
        segments: Array.isArray(result?.segments) ? result.segments : [],
        language_detected: result?.language || msg.language,
        duration_sec: result?.duration_sec ?? msg.samples.length / (msg.sampleRate || 16000),
      });
      return;
    }

    if (type === 'stream_start') {
      if (typeof mod.createStream !== 'function') {
        postError(
          requestId,
          'WASM_API_MISMATCH',
          'Loaded TinyASR WASM module does not export createStream().'
        );
        return;
      }
      if (activeStream && typeof activeStream.close === 'function') {
        await activeStream.close();
      }
      activeStream = await mod.createStream({
        language: msg.language,
        packBytes: msg.packBytes,
        vadBytes: msg.vadBytes,
        sampleRate: msg.sampleRate || 16000,
        itn: msg.itn !== false,
      });
      loadedLanguage = msg.language;
      self.postMessage({
        type: 'stream_ready',
        requestId,
        language: loadedLanguage,
        realtime_mode: 'native-streaming',
        threaded,
      });
      return;
    }

    if (type === 'stream_chunk') {
      if (!activeStream) {
        postError(requestId, 'STREAM_NOT_STARTED', 'TinyASR stream has not been started.');
        return;
      }
      const events = await activeStream.push(msg.pcm);
      for (const ev of events || []) {
        self.postMessage(ev);
      }
      return;
    }

    if (type === 'stream_stop') {
      if (activeStream && typeof activeStream.finish === 'function') {
        const events = await activeStream.finish();
        for (const ev of events || []) {
          self.postMessage(ev);
        }
        if (typeof activeStream.close === 'function') {
          await activeStream.close();
        }
      }
      activeStream = null;
      self.postMessage({ type: 'done', requestId });
      return;
    }

    postError(requestId, 'UNKNOWN_MESSAGE', `Unsupported worker message type: ${String(type)}`);
  } catch (err) {
    postError(requestId, 'WASM_RUNTIME_ERROR', err?.message || String(err));
  }
};
