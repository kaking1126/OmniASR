/**
 * ES module bridge for the raw Apache-2.0 TinyASR WebAssembly build
 * (`dkaraush/tinyasr`, `web/tinyasr.wasm`).
 *
 * Wraps the C API exported by `tinyasr.wasm` (`tinyasr.h` + `tinylid.h`),
 * including automatic gzip decompression for `.tzf.gz` / `.bin.gz` / `.onnx.gz`
 * packs, Silero VAD loading, and OmniASR's worker event contract.
 */

let exportsObj = null;
let initPromise = null;
let cachedVadBytes = null;
let lidHandle = 0;
let lidByteLength = 0;
let lidVadSet = false;
let lidLangs = [];
const loadedModels = new Map(); // language key -> { ptr, lang, allLangs }

const encoder = new TextEncoder();
const decoder = new TextDecoder();

function mem() {
  return new Uint8Array(exportsObj.memory.buffer);
}

function readCStr(ptr) {
  if (!ptr) return '';
  const bytes = mem();
  let end = ptr;
  while (bytes[end] !== 0) end += 1;
  return decoder.decode(bytes.subarray(ptr, end));
}

function allocBytes(bytes) {
  const ptr = exportsObj.tinyasr_alloc(bytes.length);
  mem().set(bytes, ptr);
  return { ptr, len: bytes.length };
}

function allocCStr(str) {
  return allocBytes(encoder.encode(`${str}\0`));
}

function freeBuf(buf) {
  if (buf && buf.ptr) {
    exportsObj.tinyasr_dealloc(buf.ptr, buf.len);
  }
}

function withFloat32(samples, fn) {
  const floatData = samples instanceof Float32Array ? samples : new Float32Array(samples);
  const byteLen = floatData.length * 4;
  const ptr = exportsObj.tinyasr_alloc(byteLen);
  new Float32Array(exportsObj.memory.buffer, ptr, floatData.length).set(floatData);
  try {
    return fn(ptr, floatData.length);
  } finally {
    exportsObj.tinyasr_dealloc(ptr, byteLen);
  }
}

function toUint8(input) {
  if (input instanceof Uint8Array) return input;
  if (input instanceof ArrayBuffer) return new Uint8Array(input);
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  throw new Error('Expected binary model buffer.');
}

function pcmToFloat32(pcm) {
  if (pcm instanceof Float32Array) return pcm;
  const int16 =
    pcm instanceof Int16Array
      ? pcm
      : pcm instanceof ArrayBuffer
        ? new Int16Array(pcm)
        : ArrayBuffer.isView(pcm)
          ? new Int16Array(pcm.buffer, pcm.byteOffset, Math.floor(pcm.byteLength / 2))
          : null;
  if (!int16) throw new Error('Unsupported PCM buffer type.');
  const out = new Float32Array(int16.length);
  for (let i = 0; i < int16.length; i += 1) {
    out[i] = int16[i] / (int16[i] < 0 ? 0x8000 : 0x7fff);
  }
  return out;
}

export async function gunzipIfNeeded(input) {
  const u8 = toUint8(input);
  if (u8.length < 2 || u8[0] !== 0x1f || u8[1] !== 0x8b) {
    return u8;
  }
  if (typeof DecompressionStream !== 'function') {
    throw new Error('DecompressionStream("gzip") is unavailable in this browser.');
  }
  const stream = new Blob([u8]).stream().pipeThrough(new DecompressionStream('gzip'));
  const unpacked = await new Response(stream).arrayBuffer();
  return new Uint8Array(unpacked);
}

function joinWords(words) {
  if (!Array.isArray(words) || words.length === 0) return '';
  let out = '';
  for (let i = 0; i < words.length; i += 1) {
    const w = words[i];
    const text = String(w?.text ?? '');
    if (!text) continue;
    if (text === '\n' || text === '\n\n') {
      out += text;
      continue;
    }
    const prev = i > 0 ? String(words[i - 1]?.text ?? '') : '';
    const needSpace = i > 0 && !w.join && prev !== '\n' && prev !== '\n\n' && out.length > 0;
    out += (needSpace ? ' ' : '') + text;
  }
  return out.trim();
}

function resolveModelLanguage(modelPtr, requestedLang) {
  const count = exportsObj.tinyasr_lang_count(modelPtr);
  const allLangs = [];
  for (let i = 0; i < count; i += 1) {
    allLangs.push(readCStr(exportsObj.tinyasr_lang(modelPtr, i)));
  }
  const req = String(requestedLang || '').trim();
  const reqLower = req.toLowerCase();

  const exact = allLangs.find((code) => code.toLowerCase() === reqLower);
  if (exact) return { lang: exact, allLangs };

  if (reqLower === 'zh') {
    const hans = allLangs.find((code) => code.toLowerCase() === 'zh-hans');
    if (hans) return { lang: hans, allLangs };
  }

  const prefixed = allLangs.find((code) => code.toLowerCase().startsWith(`${reqLower}-`));
  if (prefixed) return { lang: prefixed, allLangs };

  return { lang: req, allLangs };
}

function baseLang(code) {
  const str = String(code || '').trim();
  if (!str) return '';
  return str.split('-')[0].toLowerCase();
}

export async function init(opts = {}) {
  if (exportsObj) return exportsObj;
  if (initPromise) return initPromise;

  const wasmUrl = typeof opts === 'string' ? opts : opts.wasmUrl || '/tinyasr/tinyasr.wasm';
  const imports = {
    env: {
      now: () => (typeof performance !== 'undefined' ? performance.now() : Date.now()) / 1000,
    },
  };

  initPromise = (async () => {
    const resp = await fetch(wasmUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch TinyASR WASM from ${wasmUrl} (HTTP ${resp.status})`);
    }
    let result;
    if (typeof WebAssembly.instantiateStreaming === 'function') {
      try {
        result = await WebAssembly.instantiateStreaming(resp.clone(), imports);
      } catch {
        const bytes = await resp.arrayBuffer();
        result = await WebAssembly.instantiate(bytes, imports);
      }
    } else {
      const bytes = await resp.arrayBuffer();
      result = await WebAssembly.instantiate(bytes, imports);
    }
    exportsObj = result.instance.exports;
    return exportsObj;
  })();

  try {
    return await initPromise;
  } catch (err) {
    initPromise = null;
    throw err;
  }
}

export default init;

export async function loadModel(packBytes, { language = 'en', vadBytes = null } = {}) {
  await init();
  if (vadBytes) {
    cachedVadBytes = await gunzipIfNeeded(vadBytes);
  }
  const key = String(language || '').toLowerCase();
  if (loadedModels.has(key)) {
    return loadedModels.get(key);
  }
  if (!packBytes) {
    throw new Error(`No model pack bytes provided for language "${language}".`);
  }
  if (!cachedVadBytes) {
    throw new Error('Silero VAD bytes (silero_vad.onnx.gz) are required to load TinyASR models.');
  }

  const asrRaw = await gunzipIfNeeded(packBytes);
  const asrBuf = allocBytes(asrRaw);
  const vadBuf = allocBytes(cachedVadBytes);
  const errPtr = exportsObj.tinyasr_alloc(512);
  mem()[errPtr] = 0;

  let modelPtr = 0;
  try {
    modelPtr = exportsObj.tinyasr_load(
      asrBuf.ptr,
      asrBuf.len,
      vadBuf.ptr,
      vadBuf.len,
      errPtr,
      512
    );
    const errMsg = readCStr(errPtr);
    if (!modelPtr) {
      throw new Error(errMsg || `tinyasr_load failed for "${language}".`);
    }
  } finally {
    freeBuf(asrBuf);
    freeBuf(vadBuf);
    exportsObj.tinyasr_dealloc(errPtr, 512);
  }

  const { lang, allLangs } = resolveModelLanguage(modelPtr, language);
  const entry = { ptr: modelPtr, lang, allLangs };
  loadedModels.set(key, entry);
  return entry;
}

/**
 * Spoken language ID over speech-only audio (Silero VAD via tinylid_set_vad).
 * Returns { lang, p, probs, speechSec }. lang is '' when there is not enough speech.
 * yueBias multiplies the Cantonese probability before the argmax (zh/yue are acoustically
 * close and tinylid tends to lean to zh on short, code-switched Cantonese).
 */
export async function detectLanguage(
  samples,
  {
    lidBytes,
    vadBytes = null,
    candidates = 'zh,yue,en',
    minSpeechSec = 0,
    yueBias = 1.0,
  } = {}
) {
  await init();
  if (!lidBytes && !lidHandle) {
    throw new Error('tinylid.bin.gz bytes are required for language detection.');
  }
  if (lidBytes) {
    const raw = await gunzipIfNeeded(lidBytes);
    if (!lidHandle || raw.length !== lidByteLength) {
      if (lidHandle) exportsObj.tinylid_free(lidHandle);
      const ptr = exportsObj.tinylid_alloc(raw.length);
      mem().set(raw, ptr);
      try {
        lidHandle = exportsObj.tinylid_load(ptr, raw.length);
      } finally {
        exportsObj.tinylid_dealloc(ptr, raw.length);
      }
      if (!lidHandle) {
        lidByteLength = 0;
        throw new Error('tinylid_load failed: invalid tinylid model.');
      }
      lidByteLength = raw.length;
      lidVadSet = false;
      lidLangs = [];
      const n = exportsObj.tinylid_num_languages(lidHandle);
      for (let i = 0; i < n; i += 1) {
        lidLangs.push(readCStr(exportsObj.tinylid_language(lidHandle, i)));
      }
    }
  }

  if (!lidVadSet && (vadBytes || cachedVadBytes)) {
    const vadRaw = vadBytes ? await gunzipIfNeeded(vadBytes) : cachedVadBytes;
    if (!cachedVadBytes) cachedVadBytes = vadRaw;
    const vp = exportsObj.tinylid_alloc(vadRaw.length);
    mem().set(vadRaw, vp);
    try {
      lidVadSet = exportsObj.tinylid_set_vad(lidHandle, vp, vadRaw.length) === 0;
    } finally {
      exportsObj.tinylid_dealloc(vp, vadRaw.length);
    }
  }

  const floatData = pcmToFloat32(samples);
  const nLangs = lidLangs.length;
  const audioByteLen = Math.max(1, floatData.length) * 4;
  const audioPtr = exportsObj.tinylid_alloc(audioByteLen);
  const speechPtr = exportsObj.tinylid_alloc(audioByteLen);
  const probsPtr = exportsObj.tinylid_alloc(nLangs * 4);
  const outPtr = exportsObj.tinylid_alloc(nLangs * 4);
  const candBuf = encoder.encode(`${candidates}\0`);
  const candPtr = exportsObj.tinylid_alloc(candBuf.length);

  try {
    new Float32Array(exportsObj.memory.buffer, audioPtr, floatData.length).set(floatData);

    // Speech only (music / noise / silence removed), as recommended by tinylid.h.
    let speechLen = floatData.length;
    let inputPtr = audioPtr;
    if (lidVadSet) {
      const written = Number(
        exportsObj.tinylid_speech(lidHandle, audioPtr, floatData.length, speechPtr)
      );
      if (written >= 0) {
        speechLen = written;
        inputPtr = speechPtr;
      }
    }
    const speechSec = speechLen / 16000;
    if (speechLen < 8000 || speechSec < minSpeechSec) {
      return { lang: '', p: 0, probs: {}, speechSec };
    }

    const usedLen = Math.min(speechLen, 16000 * 30);
    const rc = exportsObj.tinylid_predict(lidHandle, inputPtr, usedLen, 16000, 0, probsPtr);
    if (rc !== 0) {
      return { lang: '', p: 0, probs: {}, speechSec };
    }
    mem().set(candBuf, candPtr);
    exportsObj.tinylid_restrict(lidHandle, probsPtr, candPtr, outPtr);
    const restricted = new Float32Array(exportsObj.memory.buffer, outPtr, nLangs).slice();

    const wanted = candidates.split(',').map((c) => c.trim().toLowerCase()).filter(Boolean);
    const probs = {};
    let total = 0;
    for (let i = 0; i < nLangs; i += 1) {
      const code = baseLang(lidLangs[i]);
      if (!wanted.includes(code)) continue;
      let value = restricted[i];
      if (code === 'yue') value *= yueBias;
      probs[code] = (probs[code] || 0) + value;
      total += value;
    }
    let best = '';
    let bestP = 0;
    for (const [code, value] of Object.entries(probs)) {
      const norm = total > 0 ? value / total : 0;
      probs[code] = Number(norm.toFixed(4));
      if (norm > bestP) {
        bestP = norm;
        best = code;
      }
    }
    return { lang: best, p: bestP, probs, speechSec };
  } finally {
    exportsObj.tinylid_dealloc(audioPtr, audioByteLen);
    exportsObj.tinylid_dealloc(speechPtr, audioByteLen);
    exportsObj.tinylid_dealloc(probsPtr, nLangs * 4);
    exportsObj.tinylid_dealloc(outPtr, nLangs * 4);
    exportsObj.tinylid_dealloc(candPtr, candBuf.length);
  }
}

export async function transcribe(
  samples,
  {
    language = 'en',
    packBytes,
    vadBytes,
    sampleRate = 16000,
    beam = 1,
  } = {}
) {
  const model = await loadModel(packBytes, { language, vadBytes });
  const floatData = pcmToFloat32(samples);
  const langBuf = allocCStr(model.lang);
  const errPtr = exportsObj.tinyasr_alloc(512);
  mem()[errPtr] = 0;

  let fileHandle = 0;
  try {
    fileHandle = exportsObj.tinyasr_file_new(model.ptr, langBuf.ptr, beam, errPtr, 512);
    const errMsg = readCStr(errPtr);
    if (!fileHandle) {
      throw new Error(errMsg || `tinyasr_file_new failed for "${model.lang}".`);
    }
  } finally {
    freeBuf(langBuf);
    exportsObj.tinyasr_dealloc(errPtr, 512);
  }

  const segments = [];
  const allWords = [];
  const drain = () => {
    for (;;) {
      const jsonPtr = exportsObj.tinyasr_file_next(fileHandle);
      if (!jsonPtr) break;
      const words = JSON.parse(readCStr(jsonPtr) || '[]');
      if (Array.isArray(words) && words.length > 0) {
        allWords.push(...words);
        const segText = joinWords(words);
        if (segText) {
          segments.push({
            start: Number(words[0].start ?? 0),
            end: Number(words[words.length - 1].end ?? 0),
            text: segText,
            language: baseLang(model.lang) || language,
          });
        }
      }
    }
  };

  try {
    const chunkSize = 80000;
    for (let off = 0; off < floatData.length; off += chunkSize) {
      const slice = floatData.subarray(off, Math.min(off + chunkSize, floatData.length));
      withFloat32(slice, (ptr, len) => {
        exportsObj.tinyasr_file_push(fileHandle, ptr, len);
      });
      drain();
    }
    exportsObj.tinyasr_file_finish(fileHandle);
    drain();
    const detected = baseLang(readCStr(exportsObj.tinyasr_file_lang(fileHandle))) || language;
    return {
      text: joinWords(allWords),
      segments,
      language: detected,
      duration_sec: floatData.length / (sampleRate || 16000),
    };
  } finally {
    exportsObj.tinyasr_file_free(fileHandle);
  }
}

export async function createStream({
  language = 'en',
  packBytes,
  vadBytes,
  beam = 1,
} = {}) {
  const model = await loadModel(packBytes, { language, vadBytes });
  const langBuf = allocCStr(model.lang);
  const errPtr = exportsObj.tinyasr_alloc(512);
  mem()[errPtr] = 0;

  let sessionPtr = 0;
  try {
    sessionPtr = exportsObj.tinyasr_session_new(
      model.ptr,
      langBuf.ptr,
      exportsObj.tinyasr_clock(),
      beam,
      0,
      errPtr,
      512
    );
    const errMsg = readCStr(errPtr);
    if (!sessionPtr) {
      throw new Error(errMsg || `tinyasr_session_new failed for "${model.lang}".`);
    }
  } finally {
    freeBuf(langBuf);
    exportsObj.tinyasr_dealloc(errPtr, 512);
  }

  const outLang = baseLang(model.lang) || language;
  let closed = false;

  const mapEvents = (rawJson) => {
    const events = JSON.parse(rawJson || '[]');
    const out = [];
    for (const ev of events) {
      if (ev.type === 'commit' || ev.type === 'replace') {
        const text = joinWords(ev.words);
        if (text) {
          out.push({
            type: 'final',
            text,
            language: outLang,
            start: Number(ev.words?.[0]?.start ?? 0),
            end: Number(ev.words?.[ev.words.length - 1]?.end ?? 0),
          });
        }
      } else if (ev.type === 'partial') {
        const combined = [...(ev.open || []), ...(ev.tail || [])];
        const text = joinWords(combined);
        if (text) {
          out.push({
            type: 'partial',
            text,
            language: outLang,
            start: Number(combined[0]?.start ?? 0),
            end: Number(combined[combined.length - 1]?.end ?? 0),
          });
        }
      }
    }
    return out;
  };

  return {
    async push(pcm) {
      if (closed || !sessionPtr) return [];
      const floatData = pcmToFloat32(pcm);
      if (floatData.length === 0) return [];
      const jsonStr = withFloat32(floatData, (ptr, len) =>
        readCStr(exportsObj.tinyasr_session_push(sessionPtr, ptr, len))
      );
      return mapEvents(jsonStr);
    },
    async finish() {
      if (closed || !sessionPtr) return [];
      const jsonStr = readCStr(exportsObj.tinyasr_session_finish(sessionPtr));
      return mapEvents(jsonStr);
    },
    async close() {
      if (closed) return;
      closed = true;
      if (sessionPtr) {
        exportsObj.tinyasr_session_free(sessionPtr);
        sessionPtr = 0;
      }
    },
  };
}
