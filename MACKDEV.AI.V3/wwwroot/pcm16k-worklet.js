// /pcm16k-worklet.js
class Pcm16kWriter extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetSr = 16000;
    this.frameMs = opts.frameMs || 20;
    this.frameSamples = Math.round(this.targetSr * (this.frameMs / 1000)); // ~320
    this.seq = 0;

    this.srcSr = sampleRate;          // input rate (e.g., 48k)
    this.ratio = this.srcSr / this.targetSr;
    this._resampled = [];

    // tiny lowpass for decimation
    this.fir = new Float32Array([0.045,0.09,0.135,0.18,0.2,0.18,0.135,0.09,0.045]);
    this.firN = this.fir.length;
    this.firBuf = new Float32Array(this.firN - 1);

    // simple VAD state
    this.cfg = { startDb: 8, stopDb: 3, hangMs: 400, preRollFrames: 4, minStartFrames: 2, postOnVadOnly: false };
    this.vadOn = false;
    this.vadLastOnMs = 0;

    this.port.onmessage = (e) => {
      Object.assign(this.cfg, e.data || {});
    };
  }
  static get parameterDescriptors() { return []; }

  _lowpass(input) {
    const N = input.length, L = this.firN;
    const out = new Float32Array(N);
    const tmp = new Float32Array((L - 1) + N);
    tmp.set(this.firBuf, 0);
    tmp.set(input, L - 1);
    for (let i = 0; i < N; i++) {
      let s = 0.0;
      for (let k = 0; k < L; k++) s += tmp[i + k] * this.fir[k];
      out[i] = s;
    }
    this.firBuf.set(tmp.subarray(N, N + (L - 1)));
    return out;
  }
  _resampleTo16k(input) {
    const lp = this._lowpass(input);
    const outLen = Math.floor(lp.length / this.ratio);
    const out = new Float32Array(outLen);
    let pos = 0.0;
    for (let i = 0; i < outLen; i++) {
      const i0 = Math.floor(pos), i1 = Math.min(i0 + 1, lp.length - 1);
      const t = pos - i0;
      out[i] = (1 - t) * lp[i0] + t * lp[i1];
      pos += this.ratio;
    }
    return out;
  }
  _floatToPCM16LE(float32) {
    const buf = new ArrayBuffer(float32.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < float32.length; i++) {
      let s = Math.max(-1, Math.min(1, float32[i]));
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
    return buf;
  }
  _blockEnergyDb(x) {
    // log RMS -> rough dB scale
    let s=0; for (let i=0;i<x.length;i++) s += x[i]*x[i];
    const rms = Math.sqrt(s / Math.max(1, x.length));
    return 20 * Math.log10(rms + 1e-6) + 100; // shift into ~0..100ish range
  }
  process(inputs, outputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch0 = input[0];
    if (!ch0) return true;

    // VAD per render quantum
    const db = this._blockEnergyDb(ch0);
    const nowMs = currentTime * 1000; // AudioWorklet's timeline (good enough)

    if (!this.vadOn && db >= this.cfg.startDb) {
      this.vadOn = true; this.vadLastOnMs = nowMs;
      this.port.postMessage({ type: 'vad', state: 'start', db, t: nowMs });
    } else if (this.vadOn && db <= this.cfg.stopDb && (nowMs - this.vadLastOnMs) > this.cfg.hangMs) {
      this.vadOn = false;
      this.port.postMessage({ type: 'vad', state: 'end', db, t: nowMs });
    }

    // Resample, accumulate, emit 20ms frames
    const y = this._resampleTo16k(ch0);
    for (let i=0;i<y.length;i++) this._resampled.push(y[i]);

    while (this._resampled.length >= this.frameSamples) {
      const frame = this._resampled.splice(0, this.frameSamples);
      const pcm = this._floatToPCM16LE(frame);
      // Always send frames; page JS stamps ts and forwards to server
        const frameEndMs = currentTime * 1000;        // AudioContext clock in ms
        this.port.postMessage({
            type: 'frame',
            buffer: pcm,
            seq: this.seq++,
            tMs: frameEndMs
        }, [pcm]);
    }

    return true;
  }
}
registerProcessor('pcm16k-writer', Pcm16kWriter);
