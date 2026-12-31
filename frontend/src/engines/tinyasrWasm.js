import {
  defaultLanguageRegistry,
  getEnabledLanguages,
  findLanguageEntry,
} from '../config/languages.js';

export const TINYASR_PACKS = {
  zh: { file: 'zh.tzf.gz', mb: 37.2 },
  yue: { file: 'yue.tzf.gz', mb: 39.7 },
  en: { file: 'en-ru-uk.tzf.gz', mb: 33.4 },
};

export const TINYLID_PACK = { file: 'tinylid.bin.gz', mb: 3.9 };
export const TINYASR_VAD_PACK = { file: 'silero_vad.onnx.gz', mb: 1.9 };
export const MAX_BROWSER_FILE_BYTES = 25 * 1024 * 1024;
export const MAX_BROWSER_DURATION_SEC = 600;
const LID_BUFFER_SAMPLES = 16000 * 2; // ~2 seconds at 16 kHz
const CACHE_NAME = 'omniasr-tinyasr-v1';

// Staged real-time auto-detect (mirrors the upstream tinyasr demo): run tinylid once
// [seconds of SPEECH heard, minimum probability] is reached; later stages hear more and can
// correct an early wrong guess, replaying the audio so far into the right model.
export const LID_STAGES = [
  [1, 0.85],
  [2, 0.72],
  [3, 0.62],
  [5, 0.55],
  [8, 0.5],
  [12, 0.45],
];
const LID_RECHECK_SAMPLES = 8000; // re-run LID at most every 0.5 s of new audio
const MAX_HISTORY_SAMPLES = 16000 * 30; // tinylid only uses the first 30 s
// zh and yue sound alike; tinylid leans to zh on short or code-switched Cantonese.
export const YUE_BIAS = 1.35;
const LAST_LANG_KEY = 'omniasr.tinyasr.lastLang';

function loadLastLang() {
  try {
    return globalThis.localStorage?.getItem(LAST_LANG_KEY) || null;
  } catch {
    return null;
  }
}

function saveLastLang(lang) {
  try {
    globalThis.localStorage?.setItem(LAST_LANG_KEY, lang);
  } catch {
    // ignore storage errors
  }
}

export class TinyAsrError extends Error {
  constructor(message, { errorCode = 'TINYASR_ERROR', details = null } = {}) {
    super(message);
    this.name = 'TinyAsrError';
    this.errorCode = errorCode;
    this.details = details;
  }
}

export function getDefaultAssetBase() {
  const configured =
    typeof import.meta !== 'undefined' && import.meta.env
      ? import.meta.env.VITE_TINYASR_ASSET_BASE
      : '';
  return normalizeAssetBase(configured || '/tinyasr/');
}

export function getDefaultWasmBase() {
  const configured =
    typeof import.meta !== 'undefined' && import.meta.env
      ? import.meta.env.VITE_TINYASR_WASM_BASE
      : '';
  return normalizeAssetBase(configured || '/tinyasr/');
}

function normalizeAssetBase(base) {
  const trimmed = String(base || '/tinyasr/').trim();
  return trimmed.endsWith('/') ? trimmed : `${trimmed}/`;
}

export function isCrossOriginIsolated() {
  return typeof globalThis !== 'undefined' && Boolean(globalThis.crossOriginIsolated);
}

async function openDefaultCache() {
  if (typeof globalThis === 'undefined' || !globalThis.caches) {
    return null;
  }
  try {
    return await globalThis.caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

function resampleLinear(samples, fromRate, toRate) {
  if (fromRate === toRate) return samples;
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] ?? 0;
    const s1 = samples[idx + 1] ?? s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

async function defaultDecodeAudio(file) {
  const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
  if (!AudioCtx) {
    throw new TinyAsrError('Web Audio API is unavailable in this browser.', {
      errorCode: 'AUDIO_DECODE_UNSUPPORTED',
    });
  }
  const arrayBuffer = await file.arrayBuffer();
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    if (decoded.duration > MAX_BROWSER_DURATION_SEC) {
      throw new TinyAsrError(
        `Audio is longer than ${MAX_BROWSER_DURATION_SEC / 60} minutes. Connect a remote worker for longer files.`,
        { errorCode: 'FILE_TOO_LARGE' }
      );
    }
    const mono = new Float32Array(decoded.length);
    for (let ch = 0; ch < decoded.numberOfChannels; ch += 1) {
      const channelData = decoded.getChannelData(ch);
      for (let i = 0; i < decoded.length; i += 1) {
        mono[i] += channelData[i] / decoded.numberOfChannels;
      }
    }
    const samples = resampleLinear(mono, decoded.sampleRate, 16000);
    return { samples, durationSec: decoded.duration };
  } finally {
    if (typeof ctx.close === 'function') {
      await ctx.close().catch(() => {});
    }
  }
}

function int16ToFloat32(pcmBuffer) {
  const view =
    pcmBuffer instanceof Int16Array ? pcmBuffer : new Int16Array(pcmBuffer);
  const out = new Float32Array(view.length);
  for (let i = 0; i < view.length; i += 1) {
    out[i] = view[i] / (view[i] < 0 ? 0x8000 : 0x7fff);
  }
  return out;
}

function packInfoForLanguage(lang) {
  if (lang === 'auto') return TINYLID_PACK;
  if (lang === 'vad') return TINYASR_VAD_PACK;
  return TINYASR_PACKS[lang] || null;
}

export function createTinyAsrWasmClient({
  assetBase = getDefaultAssetBase(),
  wasmBase = getDefaultWasmBase(),
  workerFactory = () => new globalThis.Worker('/tinyasr/worker.js?v=3', { type: 'module' }),
  fetchImpl = (...args) => globalThis.fetch(...args),
  cacheApi = null,
  languageRegistry = defaultLanguageRegistry,
  decodeAudio = defaultDecodeAudio,
} = {}) {
  const normalizedBase = normalizeAssetBase(assetBase);
  const normalizedWasmBase = normalizeAssetBase(wasmBase);
  let workerInstance = null;
  let workerReadyPromise = null;
  let nextReqId = 1;
  const pendingRequests = new Map();

  function supportedCodes() {
    const enabled = getEnabledLanguages(languageRegistry).map((l) => l.code);
    const out = [];
    if (enabled.includes('auto')) out.push('auto');
    for (const code of Object.keys(TINYASR_PACKS)) {
      if (enabled.includes(code)) out.push(code);
    }
    return out;
  }

  function isLanguageSupportedAndEnabled(code) {
    if (!code || !TINYASR_PACKS[code]) return false;
    const entry = findLanguageEntry(languageRegistry, code);
    return Boolean(entry && entry.enabled);
  }

  async function getCache() {
    if (cacheApi) return cacheApi;
    return openDefaultCache();
  }

  function packUrl(lang) {
    const pack = packInfoForLanguage(lang);
    return pack ? `${normalizedBase}${pack.file}` : null;
  }

  function describe() {
    return {
      id: 'tinyasr-wasm',
      name: 'TinyASR (In-Browser WASM)',
      family: 'tinyasr',
      status: 'ready',
      available: true,
      supports_file: true,
      supports_realtime: true,
      realtime_mode: 'native-streaming',
      languages: supportedCodes(),
      loaded: Boolean(workerInstance),
      heavy: false,
      threads: isCrossOriginIsolated() ? 'multi' : 'single',
      asset_base: normalizedBase,
    };
  }

  async function checkPackCached(lang) {
    const url = packUrl(lang);
    if (!url) return false;
    const cache = await getCache();
    if (!cache) return false;
    const match = await cache.match(url);
    return Boolean(match);
  }

  async function readCachedPack(lang) {
    const url = packUrl(lang);
    if (!url) return null;
    const cache = await getCache();
    if (!cache) return null;
    const match = await cache.match(url);
    if (!match) return null;
    return match.arrayBuffer();
  }

  async function ensurePack(lang, onProgress) {
    const pack = packInfoForLanguage(lang);
    if (!pack) {
      throw new TinyAsrError(
        `No TinyASR model pack is configured for language "${lang}".`,
        { errorCode: 'UNSUPPORTED_LANGUAGE' }
      );
    }
    if (lang !== 'auto' && lang !== 'vad' && !isLanguageSupportedAndEnabled(lang)) {
      throw new TinyAsrError(
        `Language "${lang}" is not enabled in this OmniASR configuration.`,
        { errorCode: 'UNSUPPORTED_LANGUAGE' }
      );
    }

    const url = `${normalizedBase}${pack.file}`;
    const existing = await readCachedPack(lang);
    if (existing) {
      if (onProgress) {
        onProgress({
          file: pack.file,
          language: lang,
          loaded: existing.byteLength,
          total: existing.byteLength,
          percent: 100,
          cached: true,
        });
      }
      return existing;
    }

    const response = await fetchImpl(url);
    if (!response || !response.ok) {
      throw new TinyAsrError(
        `Failed to download TinyASR pack ${pack.file} from ${url} (HTTP ${response?.status ?? 'ERR'}).`,
        { errorCode: 'PACK_DOWNLOAD_FAILED' }
      );
    }

    const totalHeader = response.headers?.get?.('content-length');
    const total = totalHeader ? Number(totalHeader) : Math.round(pack.mb * 1024 * 1024);

    let resultBytes;
    if (response.body && typeof response.body.getReader === 'function') {
      const reader = response.body.getReader();
      const chunks = [];
      let loaded = 0;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        loaded += value.byteLength;
        if (onProgress) {
          onProgress({
            file: pack.file,
            language: lang,
            loaded,
            total,
            percent: total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0,
            cached: false,
          });
        }
      }

      const merged = new Uint8Array(loaded);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.byteLength;
      }
      resultBytes = merged.buffer;
    } else {
      resultBytes = await response.arrayBuffer();
      if (onProgress) {
        onProgress({
          file: pack.file,
          language: lang,
          loaded: resultBytes.byteLength,
          total: resultBytes.byteLength,
          percent: 100,
          cached: false,
        });
      }
    }

    const cache = await getCache();
    if (cache) {
      try {
        const ResponseCtor = globalThis.Response;
        const entry =
          typeof ResponseCtor === 'function'
            ? new ResponseCtor(resultBytes.slice(0), {
                headers: { 'Content-Type': 'application/octet-stream' },
              })
            : { arrayBuffer: async () => resultBytes.slice(0) };
        await cache.put(url, entry);
      } catch {
        // Ignore cache quota failures; caller still receives bytes in memory.
      }
    }

    return resultBytes;
  }

  function handleWorkerMessage(event) {
    const msg = event?.data || {};
    const { requestId, type } = msg;
    if (!requestId || !pendingRequests.has(requestId)) return;

    const pending = pendingRequests.get(requestId);
    pendingRequests.delete(requestId);
    if (type === 'error') {
      pending.reject(
        new TinyAsrError(msg.message || 'TinyASR worker error', {
          errorCode: msg.error_code || 'WASM_RUNTIME_ERROR',
          details: msg,
        })
      );
      return;
    }
    pending.resolve(msg);
  }

  function requestWorker(payload, timeoutMs = 120000) {
    const requestId = `req_${nextReqId++}`;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pendingRequests.delete(requestId);
        reject(
          new TinyAsrError('TinyASR worker request timed out.', {
            errorCode: 'WASM_TIMEOUT',
          })
        );
      }, timeoutMs);

      pendingRequests.set(requestId, {
        resolve: (val) => {
          clearTimeout(timer);
          resolve(val);
        },
        reject: (err) => {
          clearTimeout(timer);
          reject(err);
        },
      });

      workerInstance.postMessage({ ...payload, requestId });
    });
  }

  async function ensureWorkerReady() {
    if (workerReadyPromise) return workerReadyPromise;
    workerInstance = workerFactory();
    workerInstance.addEventListener('message', handleWorkerMessage);
    workerReadyPromise = requestWorker({
      type: 'init',
      assetBase: normalizedBase,
      wasmBase: normalizedWasmBase,
      threaded: isCrossOriginIsolated(),
    });
    return workerReadyPromise;
  }

  function buildUnsupportedChoiceResult(detectedLanguage) {
    const entry = findLanguageEntry(languageRegistry, detectedLanguage);
    const label = entry ? `${entry.nativeLabel} (${entry.label})` : String(detectedLanguage || 'unknown');
    return {
      status: 'needs_language_choice',
      detectedLanguage,
      message: `Detected language "${label}" is not available for in-browser TinyASR. Please choose a supported language explicitly or connect a remote worker.`,
    };
  }

  function buildNeedsDownloadResult(detectedLanguage) {
    const pack = TINYASR_PACKS[detectedLanguage];
    const entry = findLanguageEntry(languageRegistry, detectedLanguage);
    const label = entry ? `${entry.nativeLabel} (${entry.label})` : detectedLanguage;
    return {
      status: 'needs_download',
      detectedLanguage,
      pack,
      message: `Detected ${label}. Download the ${pack.file} pack (~${pack.mb} MB) to transcribe in your browser.`,
    };
  }

  async function transcribeFile(
    file,
    { language = 'auto', itn = true, autoDownload = false } = {},
    onProgress
  ) {
    if (!file) {
      throw new TinyAsrError('No audio file provided.', { errorCode: 'EMPTY_AUDIO' });
    }
    if (file.size > MAX_BROWSER_FILE_BYTES) {
      throw new TinyAsrError(
        `File exceeds the ${MAX_BROWSER_FILE_BYTES / (1024 * 1024)} MB in-browser TinyASR limit. Connect a remote worker for larger files (up to 95 MB).`,
        { errorCode: 'FILE_TOO_LARGE' }
      );
    }

    const decoded = await decodeAudio(file);
    let targetLanguage = language;

    if (targetLanguage === 'auto') {
      const lidCached = await checkPackCached('auto');
      if (!lidCached && !autoDownload) {
        return {
          status: 'needs_download',
          detectedLanguage: 'auto',
          pack: TINYLID_PACK,
          message: `Auto-detect requires downloading ${TINYLID_PACK.file} (~${TINYLID_PACK.mb} MB), or choose a language manually.`,
        };
      }
      const lidBytes = lidCached
        ? await readCachedPack('auto')
        : await ensurePack('auto', onProgress);

      const vadForLid = (await checkPackCached('vad'))
        ? await readCachedPack('vad')
        : await ensurePack('vad', onProgress);
      await ensureWorkerReady();
      const lidResp = await requestWorker({
        type: 'detect_language',
        samples: decoded.samples,
        lidBytes,
        vadBytes: vadForLid,
        yueBias: YUE_BIAS,
        candidates: supportedCodes().filter((c) => c !== 'auto').join(','),
        sampleRate: 16000,
      });

      const detected = lidResp.detectedLanguage;
      if (!isLanguageSupportedAndEnabled(detected)) {
        return buildUnsupportedChoiceResult(detected);
      }

      const detectedCached = await checkPackCached(detected);
      if (!detectedCached && !autoDownload) {
        return buildNeedsDownloadResult(detected);
      }
      targetLanguage = detected;
    } else {
      if (!isLanguageSupportedAndEnabled(targetLanguage)) {
        return buildUnsupportedChoiceResult(targetLanguage);
      }
      const cached = await checkPackCached(targetLanguage);
      if (!cached && !autoDownload) {
        return buildNeedsDownloadResult(targetLanguage);
      }
    }

    const packBytes = (await checkPackCached(targetLanguage))
      ? await readCachedPack(targetLanguage)
      : await ensurePack(targetLanguage, onProgress);

    const vadBytes = (await checkPackCached('vad'))
      ? await readCachedPack('vad')
      : await ensurePack('vad', onProgress);

    await ensureWorkerReady();
    const startMs = Date.now();
    const resp = await requestWorker({
      type: 'transcribe',
      samples: decoded.samples,
      language: targetLanguage,
      packBytes,
      vadBytes,
      sampleRate: 16000,
      itn,
    });

    return {
      status: 'completed',
      engine: 'tinyasr-wasm',
      language_requested: language,
      language_detected: resp.language_detected || targetLanguage,
      text: resp.text || '',
      segments: resp.segments || [],
      duration_sec: resp.duration_sec ?? decoded.durationSec,
      processing_sec: Number(((Date.now() - startMs) / 1000).toFixed(2)),
    };
  }

  async function startStream({
    language = 'auto',
    itn = true,
    onReady,
    onPartial,
    onFinal,
    onLanguageDetected,
    onNeedsDownload,
    onNeedsLanguageChoice,
    onError,
    onDone,
    onReset,
  } = {}) {
    let streamStarted = false;
    let closed = false;
    let lidBusy = false;
    let replaying = false;
    let currentLang = null;
    let confirmed = false;
    let stage = 0;
    let lastLidAt = -Infinity;
    let totalSamples = 0;
    let historySamples = 0;
    const history = []; // Int16 PCM chunks (for LID + replay on language switch)
    const pending = []; // chunks that arrive while a session is being (re)started

    const streamListener = (event) => {
      const msg = event?.data || {};
      if (msg.requestId) return;
      if (msg.type === 'partial' && onPartial) onPartial(msg);
      else if (msg.type === 'final' && onFinal) onFinal(msg);
      else if (msg.type === 'reset' && onReset) onReset(msg);
      else if (msg.type === 'error' && onError) onError(msg);
      else if (msg.type === 'done' && onDone) onDone(msg);
    };

    async function getVadBytes() {
      return (await checkPackCached('vad')) ? readCachedPack('vad') : ensurePack('vad');
    }

    function mergeHistory(chunks) {
      const parts = chunks.map((c) => int16ToFloat32(c));
      const total = parts.reduce((acc, p) => acc + p.length, 0);
      const out = new Float32Array(total);
      let offset = 0;
      for (const p of parts) {
        out.set(p, offset);
        offset += p.length;
      }
      return out;
    }

    function flushPending() {
      replaying = false;
      if (streamStarted && workerInstance) {
        while (pending.length) {
          workerInstance.postMessage({ type: 'stream_chunk', pcm: pending.shift() });
        }
      } else {
        pending.length = 0;
      }
    }

    async function launchForLanguage(targetLang, flushChunks = []) {
      const packBytes = await readCachedPack(targetLang);
      if (!packBytes) {
        const prompt = buildNeedsDownloadResult(targetLang);
        if (onNeedsDownload) onNeedsDownload(prompt);
        return prompt;
      }

      const vadBytes = await getVadBytes();

      await ensureWorkerReady();
      workerInstance.addEventListener('message', streamListener);
      const readyMsg = await requestWorker({
        type: 'stream_start',
        language: targetLang,
        packBytes,
        vadBytes,
        sampleRate: 16000,
        itn,
      });
      streamStarted = true;
      if (onReady) onReady(readyMsg);

      for (const chunk of flushChunks) {
        workerInstance.postMessage({ type: 'stream_chunk', pcm: chunk });
      }
      return { status: 'started', language: targetLang };
    }

    if (language === 'auto') {
      const lidCached = await checkPackCached('auto');
      if (!lidCached) {
        const prompt = {
          status: 'needs_download',
          detectedLanguage: 'auto',
          pack: TINYLID_PACK,
          message: `Auto-detect requires ${TINYLID_PACK.file} (~${TINYLID_PACK.mb} MB). Download it or pick a language manually.`,
        };
        if (onNeedsDownload) onNeedsDownload(prompt);
        return { sendPcm: () => false, stop: () => {}, close: () => {}, status: prompt.status };
      }
      // Start immediately in the last confirmed language (if its pack is cached) so text appears
      // right away; tinylid then confirms or switches it as more speech is heard.
      const startLang = loadLastLang();
      if (
        startLang &&
        isLanguageSupportedAndEnabled(startLang) &&
        (await checkPackCached(startLang))
      ) {
        currentLang = startLang;
        await launchForLanguage(startLang);
        if (onLanguageDetected) onLanguageDetected(startLang);
      }
      if (onReady) {
        onReady({ realtime_mode: 'native-streaming', detecting: true });
      }
    } else {
      if (!isLanguageSupportedAndEnabled(language)) {
        const prompt = buildUnsupportedChoiceResult(language);
        if (onNeedsLanguageChoice) onNeedsLanguageChoice(prompt);
        return { sendPcm: () => false, stop: () => {}, close: () => {}, status: prompt.status };
      }
      const cached = await checkPackCached(language);
      if (!cached) {
        const prompt = buildNeedsDownloadResult(language);
        if (onNeedsDownload) onNeedsDownload(prompt);
        return { sendPcm: () => false, stop: () => {}, close: () => {}, status: prompt.status };
      }
      await launchForLanguage(language);
    }

    async function runLidCheck({ final = false } = {}) {
      if (lidBusy || closed) return;
      if (!final && stage >= LID_STAGES.length) return;
      lidBusy = true;
      lastLidAt = totalSamples;
      const [needSec, minP] = final ? [0.5, 0.34] : LID_STAGES[stage];
      try {
        const samples = mergeHistory(history);
        const [lidBytes, vadBytes] = await Promise.all([readCachedPack('auto'), getVadBytes()]);
        await ensureWorkerReady();
        const resp = await requestWorker({
          type: 'detect_language',
          samples,
          lidBytes,
          vadBytes,
          minSpeechSec: needSec,
          yueBias: YUE_BIAS,
          candidates: supportedCodes().filter((c) => c !== 'auto').join(','),
          sampleRate: 16000,
        });
        if (closed) return;
        const detected = resp.detectedLanguage;
        if (!detected || (resp.speechSec ?? 0) < needSec) return; // not enough speech yet
        if (!final) stage += 1;

        const p = resp.probability ?? 0;
        const lastStage = stage >= LID_STAGES.length;
        const sure = p >= minP || (lastStage && !streamStarted && p >= 0.34);
        if (!sure) return;

        if (!isLanguageSupportedAndEnabled(detected)) {
          if (!streamStarted && onNeedsLanguageChoice) {
            onNeedsLanguageChoice(buildUnsupportedChoiceResult(detected));
          }
          return;
        }
        if (detected === currentLang) {
          confirmed = true;
          saveLastLang(detected);
          if (onLanguageDetected) onLanguageDetected(detected);
          return;
        }
        // A confirmed language only moves on a clearly surer answer (no zh/yue flip-flop).
        if (confirmed && p < 0.8) return;
        if (!(await checkPackCached(detected))) {
          if (onNeedsDownload) onNeedsDownload(buildNeedsDownloadResult(detected));
          return;
        }

        currentLang = detected;
        confirmed = true;
        saveLastLang(detected);
        if (onLanguageDetected) onLanguageDetected(detected);

        replaying = true;
        const snapshot = history.slice();
        if (!streamStarted) {
          await launchForLanguage(detected, snapshot);
        } else {
          const packBytes = await readCachedPack(detected);
          await requestWorker(
            {
              type: 'stream_replay',
              language: detected,
              packBytes,
              vadBytes,
              chunks: snapshot,
              sampleRate: 16000,
              itn,
            },
            120000
          );
        }
      } catch (err) {
        if (onError) {
          onError({
            error_code: err?.errorCode || 'LID_FAILED',
            message: err?.message || 'Language detection failed.',
          });
        }
      } finally {
        lidBusy = false;
        flushPending();
      }
    }

    return {
      sendPcm(pcmBuffer) {
        if (closed) return false;
        if (language === 'auto') {
          const n = pcmBuffer.byteLength / 2;
          history.push(pcmBuffer);
          historySamples += n;
          totalSamples += n;
          while (historySamples > MAX_HISTORY_SAMPLES && history.length > 1) {
            historySamples -= history.shift().byteLength / 2;
          }
          if (
            !lidBusy &&
            stage < LID_STAGES.length &&
            totalSamples >= LID_STAGES[stage][0] * 16000 &&
            totalSamples - lastLidAt >= LID_RECHECK_SAMPLES
          ) {
            void runLidCheck();
          }
        }
        if (replaying) {
          pending.push(pcmBuffer);
          return true;
        }
        if (streamStarted && workerInstance) {
          workerInstance.postMessage({ type: 'stream_chunk', pcm: pcmBuffer });
          return true;
        }
        return language === 'auto';
      },
      async stop() {
        if (closed) return;
        if (language === 'auto' && !streamStarted && history.length) {
          // Short utterance stopped before a sure verdict: one last check over all speech.
          for (let i = 0; i < 100 && lidBusy; i += 1) {
            await new Promise((r) => setTimeout(r, 50));
          }
          await runLidCheck({ final: true });
        }
        if (streamStarted && workerInstance) {
          try {
            await requestWorker({ type: 'stream_stop' }, 10000);
          } catch {
            // Ignore shutdown errors cleanly.
          }
        }
        if (onDone) onDone({ type: 'done' });
      },
      close() {
        closed = true;
        if (workerInstance) {
          workerInstance.removeEventListener('message', streamListener);
        }
      },
    };
  }

  function dispose() {
    if (workerInstance) {
      workerInstance.terminate();
      workerInstance = null;
      workerReadyPromise = null;
    }
    pendingRequests.clear();
  }

  return {
    describe,
    checkPackCached,
    ensurePack,
    transcribeFile,
    startStream,
    dispose,
  };
}
