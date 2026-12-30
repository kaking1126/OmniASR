/* global AudioWorkletProcessor, registerProcessor, sampleRate */

const TARGET_SAMPLE_RATE = 16000;
const CHUNK_SAMPLES = 2048; // ~128ms at 16 kHz

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._targetBuffer = new Int16Array(CHUNK_SAMPLES);
    this._offset = 0;
    this._phase = 0;
    this._lastSample = 0;

    this.port.onmessage = (event) => {
      if (event.data && event.data.type === 'flush') {
        this._flush(true);
      }
    };
  }

  _pushSample(sample) {
    const clamped = Math.max(-1, Math.min(1, sample));
    this._targetBuffer[this._offset] =
      clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    this._offset += 1;
    if (this._offset >= CHUNK_SAMPLES) {
      this._flush(false);
    }
  }

  _flush(partial) {
    if (this._offset === 0) return;
    if (partial || this._offset < CHUNK_SAMPLES) {
      const slice = this._targetBuffer.slice(0, this._offset);
      this.port.postMessage(slice.buffer, [slice.buffer]);
      this._offset = 0;
      return;
    }
    const out = new Int16Array(this._targetBuffer);
    this.port.postMessage(out.buffer, [out.buffer]);
    this._offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || input[0].length === 0) {
      return true;
    }

    const channel = input[0];
    const ratio = sampleRate / TARGET_SAMPLE_RATE;

    if (Math.abs(ratio - 1) < 1e-4) {
      for (let i = 0; i < channel.length; i += 1) {
        this._pushSample(channel[i]);
      }
      return true;
    }

    while (this._phase < channel.length) {
      const idx = Math.floor(this._phase);
      const frac = this._phase - idx;
      const s0 = idx >= 0 ? channel[idx] : this._lastSample;
      const s1 = idx + 1 < channel.length ? channel[idx + 1] : s0;
      this._pushSample(s0 + (s1 - s0) * frac);
      this._phase += ratio;
    }

    this._phase -= channel.length;
    this._lastSample = channel[channel.length - 1];
    return true;
  }
}

registerProcessor('pcm-capture-processor', PcmCaptureProcessor);
