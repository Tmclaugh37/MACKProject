class PcmFifo {
    constructor(capacitySamples = 16000 * 3) { // ~3s @16k
        this.buf = new Int16Array(capacitySamples);
        this.cap = this.buf.length;
        this.r = 0;    // read samples
        this.w = 0;    // write samples
    }
    available() {
        const { r, w, cap } = this;
        return (w >= r) ? (w - r) : (cap - (r - w));
    }
    space() { return this.cap - this.available() - 1; }
    write(int16) {
        let n = int16.length;
        if (n > this.space()) {
            // Drop oldest to make room (keep last ~cap/2)
            const drop = Math.min(this.available(), n - this.space());
            this.r = (this.r + drop) % this.cap;
        }
        // write with wrap
        const cap = this.cap;
        let w = this.w;
        let copy = Math.min(n, cap - w);
        this.buf.set(int16.subarray(0, copy), w);
        w = (w + copy) % cap;
        const left = n - copy;
        if (left > 0) {
            this.buf.set(int16.subarray(copy, copy + left), 0);
            w = left;
        }
        this.w = w;
    }
    // Read *peek* sample at offset from current r (no consume)
    at(offset) {
        const idx = (this.r + offset) % this.cap;
        return this.buf[idx];
    }
    // Consume integer count
    consume(n) {
        this.r = (this.r + n) % this.cap;
    }
}
class PCM16Playback extends AudioWorkletProcessor {
    constructor(opts) {
        super();
        this.outSr = sampleRate;               // context (usually 48000)
        this.queue = [];                       // chunks (Float32 @ outSr)
        this.cur = null; this.curIdx = 0;
        this.bufferedFrames = 0;
        this.defaultInSr = (opts?.processorOptions?.initialInputSampleRate | 0) || 16000;
        this.lastStatsAt = 0;


        this.curSid = 0;
        this.port.onmessage = (e) => {
            const m = e.data || {};
            if (m.type === 'reset') {
                this.queue.length = 0;
                this.cur = null; this.curIdx = 0;
                this.bufferedFrames = 0;
            } else if (m.type === 'setSid') {
                this.curSid = m.sid | 0;
            } else if (m.type === 'pcm16' && m.buffer) {
                if (m.sid != null && m.sid !== this.curSid) return; // drop old-session audio
                const inSr = (m.sampleRate | 0) || this.defaultInSr;
                this.enqueuePcm16(m.buffer, inSr);
            } else if (m.type === 'setRate' && m.sampleRate) {
                this.defaultInSr = m.sampleRate | 0;
            }
        };
    }

    enqueuePcm16(ab, inSr) {
        const s16 = new Int16Array(ab);
        if (s16.length === 0) return;

        // int16 -> float
        const f32 = new Float32Array(s16.length);
        for (let i = 0; i < s16.length; i++) f32[i] = s16[i] / 32768;

        // resample -> outSr
        if (inSr === this.outSr) {
            this.push(f32);
        } else {
            const outLen = Math.max(1, Math.round(f32.length * this.outSr / inSr));
            const out = new Float32Array(outLen);
            const ratio = inSr / this.outSr;           // tIn = tOut * (inSr/outSr)
            for (let i = 0; i < outLen; i++) {
                const t = i * ratio;
                const i0 = t | 0, frac = t - i0;
                const a = f32[i0] || 0;
                const b = f32[i0 + 1] || a;
                out[i] = a + (b - a) * frac;            // linear
            }
            this.push(out);
        }

        // stats ~20 Hz
        const now = currentTime;
        if (now - this.lastStatsAt > 0.05) {
            const ms = Math.round(this.bufferedFrames * 1000 / this.outSr);
            this.port.postMessage({ type: 'stats', bufferedMs: ms });
            this.lastStatsAt = now;
        }
    }

    push(chunk) {
        this.queue.push(chunk);
        this.bufferedFrames += chunk.length;
    }

    popInto(out) {
        let written = 0;
        while (written < out.length) {
            if (!this.cur || this.curIdx >= this.cur.length) {
                this.cur = this.queue.shift() || null;
                this.curIdx = 0;
                if (!this.cur) break;
            }
            const take = Math.min(out.length - written, this.cur.length - this.curIdx);
            out.set(this.cur.subarray(this.curIdx, this.curIdx + take), written);
            this.curIdx += take;
            written += take;
            this.bufferedFrames -= take;
        }
        return written;
    }

    process(_ins, outs) {
        const L = outs[0][0];
        const R = outs[0][1] ?? null;

        const written = this.popInto(L);
        if (written < L.length) {
            L.fill(0, written);
            if (R) R.fill(0, written);
        } else if (R) {
            R.set(L);
        }
        return true;
    }
}
registerProcessor('pcm16-playback', PCM16Playback);