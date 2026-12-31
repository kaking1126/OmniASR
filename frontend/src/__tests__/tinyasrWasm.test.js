import { describe, it, expect, vi, afterEach } from 'vitest';
import {
  createTinyAsrWasmClient,
  TINYASR_PACKS,
  TINYLID_PACK,
  TINYASR_VAD_PACK,
  MAX_BROWSER_FILE_BYTES,
} from '../engines/tinyasrWasm.js';

const REGISTRY = {
  version: 1,
  languages: [
    { code: 'auto', label: 'Auto-detect', nativeLabel: '自動偵測 / Auto', enabled: true, aliases: [] },
    { code: 'zh', label: 'Putonghua (Mandarin)', nativeLabel: '普通话', enabled: true, aliases: [] },
    { code: 'yue', label: 'Cantonese', nativeLabel: '廣東話 / 粵語', enabled: true, aliases: [] },
    { code: 'en', label: 'English', nativeLabel: 'English', enabled: true, aliases: [] },
    { code: 'ja', label: 'Japanese', nativeLabel: '日本語', enabled: false, aliases: [] },
    { code: 'ko', label: 'Korean', nativeLabel: '한국어', enabled: false, aliases: [] },
  ],
};

function makeFakeWorker(handler) {
  const listeners = [];
  return {
    posted: [],
    addEventListener(type, fn) {
      if (type === 'message') listeners.push(fn);
    },
    removeEventListener(type, fn) {
      const idx = listeners.indexOf(fn);
      if (idx >= 0) listeners.splice(idx, 1);
    },
    postMessage(msg) {
      this.posted.push(msg);
      const emit = (data) => {
        for (const fn of [...listeners]) fn({ data });
      };
      handler(msg, emit);
    },
    terminate() {},
  };
}

function makeFakeCache(cachedKeys = []) {
  const store = new Map(cachedKeys.map((k) => [k, new Uint8Array([1, 2, 3])]));
  return {
    async match(url) {
      if (!store.has(url)) return undefined;
      const bytes = store.get(url);
      return {
        arrayBuffer: async () => bytes.buffer.slice(0),
      };
    },
    async put(url, resp) {
      const buf = await resp.arrayBuffer();
      store.set(url, new Uint8Array(buf));
    },
  };
}

describe('tinyasrWasm client', () => {
  const originalIsolated = Object.getOwnPropertyDescriptor(globalThis, 'crossOriginIsolated');

  afterEach(() => {
    if (originalIsolated) {
      Object.defineProperty(globalThis, 'crossOriginIsolated', originalIsolated);
    } else {
      delete globalThis.crossOriginIsolated;
    }
  });

  it('exposes exact pack filenames and 25 MB browser limit', () => {
    expect(TINYASR_PACKS.zh.file).toBe('zh.tzf.gz');
    expect(TINYASR_PACKS.yue.file).toBe('yue.tzf.gz');
    expect(TINYASR_PACKS.en.file).toBe('en-ru-uk.tzf.gz');
    expect(TINYLID_PACK.file).toBe('tinylid.bin.gz');
    expect(TINYASR_VAD_PACK.file).toBe('silero_vad.onnx.gz');
    expect(MAX_BROWSER_FILE_BYTES).toBe(25 * 1024 * 1024);
  });

  it('detects crossOriginIsolated for multi-thread vs single-thread mode', () => {
    Object.defineProperty(globalThis, 'crossOriginIsolated', { value: true, configurable: true });
    const isolated = createTinyAsrWasmClient({ languageRegistry: REGISTRY });
    expect(isolated.describe().threads).toBe('multi');

    Object.defineProperty(globalThis, 'crossOriginIsolated', { value: false, configurable: true });
    const nonIsolated = createTinyAsrWasmClient({ languageRegistry: REGISTRY });
    expect(nonIsolated.describe().threads).toBe('single');
    expect(nonIsolated.describe().languages).toEqual(['auto', 'zh', 'yue', 'en']);
  });

  it('rejects files exceeding 25 MB browser cap before invoking worker', async () => {
    const workerFactory = vi.fn();
    const client = createTinyAsrWasmClient({ languageRegistry: REGISTRY, workerFactory });
    const oversized = { name: 'huge.wav', size: MAX_BROWSER_FILE_BYTES + 1 };

    await expect(client.transcribeFile(oversized, { language: 'zh' })).rejects.toMatchObject({
      errorCode: 'FILE_TOO_LARGE',
    });
    expect(workerFactory).not.toHaveBeenCalled();
  });

  it('returns needs_download when auto mode detects a supported but uncached pack (Review Focus #4)', async () => {
    const cache = makeFakeCache(['/tinyasr/tinylid.bin.gz', '/tinyasr/silero_vad.onnx.gz']);
    const fetchImpl = vi.fn();
    const worker = makeFakeWorker((msg, emit) => {
      if (msg.type === 'init') emit({ type: 'ready', requestId: msg.requestId, threaded: false });
      if (msg.type === 'detect_language') {
        emit({ type: 'language_detected', requestId: msg.requestId, detectedLanguage: 'yue' });
      }
    });

    const client = createTinyAsrWasmClient({
      assetBase: '/tinyasr/',
      languageRegistry: REGISTRY,
      workerFactory: () => worker,
      cacheApi: cache,
      fetchImpl,
      decodeAudio: async () => ({ samples: new Float32Array(16000), durationSec: 1.0 }),
    });

    const result = await client.transcribeFile(
      { name: 'clip.wav', size: 1024 },
      { language: 'auto' }
    );

    expect(result).toMatchObject({
      status: 'needs_download',
      detectedLanguage: 'yue',
      pack: TINYASR_PACKS.yue,
    });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it('returns needs_language_choice when auto mode detects disabled or unsupported language (Review Focus #4)', async () => {
    const cache = makeFakeCache(['/tinyasr/tinylid.bin.gz', '/tinyasr/silero_vad.onnx.gz']);
    const fetchImpl = vi.fn();
    const worker = makeFakeWorker((msg, emit) => {
      if (msg.type === 'init') emit({ type: 'ready', requestId: msg.requestId, threaded: false });
      if (msg.type === 'detect_language') {
        emit({ type: 'language_detected', requestId: msg.requestId, detectedLanguage: 'ja' });
      }
    });

    const client = createTinyAsrWasmClient({
      assetBase: '/tinyasr/',
      languageRegistry: REGISTRY,
      workerFactory: () => worker,
      cacheApi: cache,
      fetchImpl,
      decodeAudio: async () => ({ samples: new Float32Array(16000), durationSec: 1.0 }),
    });

    const result = await client.transcribeFile(
      { name: 'clip.wav', size: 1024 },
      { language: 'auto' }
    );

    expect(result).toMatchObject({
      status: 'needs_language_choice',
      detectedLanguage: 'ja',
    });
    expect(result.message).toMatch(/ja|Japanese|not available|explicit/i);
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it('streams download progress when ensurePack fetches a valid pack', async () => {
    const cache = makeFakeCache([]);
    const chunks = [new Uint8Array(64), new Uint8Array(64)];
    let idx = 0;
    const fetchImpl = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      headers: { get: (h) => (h.toLowerCase() === 'content-length' ? '128' : null) },
      body: {
        getReader: () => ({
          read: async () =>
            idx < chunks.length ? { done: false, value: chunks[idx++] } : { done: true },
        }),
      },
    });

    const progress = [];
    const client = createTinyAsrWasmClient({
      assetBase: 'https://cdn.example.com/tinyasr',
      languageRegistry: REGISTRY,
      cacheApi: cache,
      fetchImpl,
    });

    const bytes = await client.ensurePack('zh', (p) => progress.push(p));
    expect(bytes.byteLength).toBe(128);
    expect(fetchImpl).toHaveBeenCalledWith('https://cdn.example.com/tinyasr/zh.tzf.gz');
    expect(progress[progress.length - 1].percent).toBe(100);
    expect(await client.checkPackCached('zh')).toBe(true);
  });

  it('rejects missing WASM assets clearly without returning fake transcripts', async () => {
    const cache = makeFakeCache(['/tinyasr/zh.tzf.gz', '/tinyasr/silero_vad.onnx.gz']);
    const worker = makeFakeWorker((msg, emit) => {
      if (msg.type === 'init') emit({ type: 'ready', requestId: msg.requestId, threaded: false });
      if (msg.type === 'transcribe') {
        emit({
          type: 'error',
          requestId: msg.requestId,
          error_code: 'WASM_ASSETS_MISSING',
          message: 'TinyASR WASM binary not found at /tinyasr/tinyasr.wasm',
        });
      }
    });

    const client = createTinyAsrWasmClient({
      assetBase: '/tinyasr/',
      languageRegistry: REGISTRY,
      workerFactory: () => worker,
      cacheApi: cache,
      decodeAudio: async () => ({ samples: new Float32Array(16000), durationSec: 1.0 }),
    });

    await expect(
      client.transcribeFile({ name: 'a.wav', size: 100 }, { language: 'zh' })
    ).rejects.toMatchObject({ errorCode: 'WASM_ASSETS_MISSING' });
  });
});
