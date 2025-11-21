


(async () => {
    // ---------------------------- SignalR ----------------------------
    const hub = new signalR.HubConnectionBuilder()
        .withUrl(`${location.origin}/Hub`, { transport: signalR.HttpTransportType.WebSockets })
        .withHubProtocol(new signalR.protocols.msgpack.MessagePackHubProtocol())
        .withAutomaticReconnect()
        .build();

    hub.on("ServerVoice", m => {
        handleServerVoicePCM16(m);  // background (quiet) path)
        ensurePlaybackCtx();
    });
    hub.on("ServerVoiceAI", m => {
        handleServerVoiceAI(m);
        ensurePlaybackCtx();
    });
    hub.on("obVisionFrames", frames => { handleVisionFrames(frames); });

    // NEW: reset playback on session change
    hub.on("AvReset", ({ sid }) => {
        currentSid = sid | 0;
        bgQ.length = 0; aiQ.length = 0;
        bgNode?.port.postMessage({ type: 'reset' });
        bgNode?.port.postMessage({ type: 'setSid', sid: currentSid });
        aiNode?.port.postMessage({ type: 'reset' });
        aiNode?.port.postMessage({ type: 'setSid', sid: currentSid });
        sessionT0Ms = null; aSeq = 0; vSeq = 0; audCache.length = 0;
        if (img) img.src = '';
        ensurePlaybackCtx();            // <-- add this
    });
    hub.on('RebaseCapture', () => {
        sessionT0Ms = null;
        aSeq = 0;
        vSeq = 0;
        audCache.length = 0;
    });

    await hub.start();

    hub.onreconnected(() => {
        ensurePlaybackCtx();
        sessionT0Ms = null;
        aSeq = 0; vSeq = 0; audCache.length = 0;

        // Flush playback queues locally; the server will soon send AvReset+sid
        bgQ.length = 0; aiQ.length = 0;
        if (bgNode) bgNode.port.postMessage({ type: 'reset' });
        if (aiNode) aiNode.port.postMessage({ type: 'reset' });
    });

    const btnSkip = document.createElement('button');
    btnSkip.textContent = 'Skip ▶▶';
    btnSkip.style.cssText = 'position:fixed;top:8px;right:8px;z-index:1000;';
    btnSkip.onclick = () => hub.invoke('SkipCurrent').catch(() => { });
    document.body.appendChild(btnSkip);

    // ------------------------ Audio: playback ------------------------
    const playbackCtx = new (window.AudioContext || window.webkitAudioContext)();
    let bgNode = null, aiNode = null;
    let bgGain = null, aiGain = null;
    let bgStats = { bufferedMs: 0 }, aiStats = { bufferedMs: 0 };
    let currentSid = 0; 
    async function initPlayback() {
        await playbackCtx.audioWorklet.addModule('/pcm16-playback-worklet.js');

        // Background (quiet) chain
        bgNode = new AudioWorkletNode(playbackCtx, 'pcm16-playback', {
            processorOptions: { initialInputSampleRate: 16000, targetLatencyMs: 240 }
        });
        bgGain = playbackCtx.createGain();
        bgGain.gain.value = BASE_BG; // pretty quiet baseline
        bgNode.connect(bgGain).connect(playbackCtx.destination);
        bgNode.port.onmessage = e => { if (e.data?.type === 'stats') bgStats = e.data; };

        // AI (loud) chain
        aiNode = new AudioWorkletNode(playbackCtx, 'pcm16-playback', {
            processorOptions: { initialInputSampleRate: 16000, targetLatencyMs: 120 }
        });
        aiGain = playbackCtx.createGain();
        aiGain.gain.value = 1.0; // louder than playback
        aiNode.connect(aiGain).connect(playbackCtx.destination);
        aiNode.port.onmessage = e => { if (e.data?.type === 'stats') aiStats = e.data; };



        // Make sure nodes know the current sid (0 at first; AvReset will update)
        bgNode.port.postMessage({ type: 'setSid', sid: currentSid });
        aiNode.port.postMessage({ type: 'setSid', sid: currentSid });

        document.addEventListener('click', ensurePlaybackCtx, { once: true });
    }

    function ensurePlaybackCtx() {
        if (playbackCtx.state !== 'running') playbackCtx.resume().catch(() => { });
    }

    // 60 FPS fixed-step loop with frame-skips and no overlaps.
    const FPS = 30;
    const STEP = 1000 / FPS; // ~16.6667 ms

    let rafId = 0;
    let running = false;
    let nextAt = 0;   // next scheduled logic tick (in perf.now time)

    function startLoop() {
        if (running) return;
        running = true;
        const now = performance.now();
        nextAt = now + STEP;
        rafId = requestAnimationFrame(tick);
    }

    function stopLoop() {
        if (!running) return;
        running = false;
        cancelAnimationFrame(rafId);
        rafId = 0;
    }

    function tick(now) {
        if (!running) return;
        rafId = requestAnimationFrame(tick);

        if (now < nextAt) return;

        const behind = now - nextAt;
        const drops = Math.floor(behind / STEP);
        nextAt += (drops + 1) * STEP;

        update(STEP / 1000);
    }

    // Example stubs:
    function update(dtSeconds) {
        // if you want to drive anything per-frame, do it here
        intakeAudioPlayback();
    }
    function intakeAudioPlayback() { }

    const FLUSH_MS = 100;       // send ~5 frames (100ms) per flush
    const MAX_PER_FLUSH = 5;    // 5 × 20ms = 100ms
    function flushAudioCache() {
        if (hub.state !== signalR.HubConnectionState.Connected) return;
        if (audCache.length === 0) return;

        const take = Math.min(MAX_PER_FLUSH, audCache.length);
        const batch = new Array(take);

        for (let i = 0; i < take; i++) batch[i] = audCache.shift();
        hub.invoke("AudB", batch).catch(() => { });
    }

    document.addEventListener('visibilitychange', () => {
        if (document.hidden) stopLoop();
        else startLoop();
    });

    // ------------------------ Queues & handlers ------------------------
    const bgQ = []; // background (ServerVoice)
    const aiQ = []; // AI (ServerVoiceAI)

    function normalizePcm16(raw) {
        if (!raw) return null;
        if (raw instanceof Int16Array) return raw;
        if (raw instanceof ArrayBuffer) return new Int16Array(raw);
        if (Array.isArray(raw)) return Int16Array.from(raw);
        if (raw?.type === 'Buffer' && Array.isArray(raw.data)) return Int16Array.from(raw.data);
        if (raw?.buffer instanceof ArrayBuffer && raw.BYTES_PER_ELEMENT === 2) return raw;
        console.warn('Unknown pcm shape', raw);
        return null;
    }

    // Background path (quiet)
    function handleServerVoicePCM16(msg) {
        const sr = msg?.sampleRate ?? msg?.SampleRate ?? 16000;
        const pcm = normalizePcm16(msg?.pcm16 ?? msg?.Pcm16);
        const sid = (msg?.sid | 0) ?? currentSid;
        if (!pcm) return;
        // Drop stale packets (old sessions)
        if (sid !== currentSid) return;
        bgQ.push({ buf: pcm.buffer, sr, sid });
    }

    // AI path (loud)
    function handleServerVoiceAI(msg) {
        const sr = msg?.sampleRate ?? msg?.SampleRate ?? 16000;
        const pcm = normalizePcm16(msg?.pcm16 ?? msg?.Pcm16);
        const sid = (msg?.sid | 0) ?? currentSid;
        if (!pcm) return;
        if (sid !== currentSid) return;
        aiQ.push({ buf: pcm.buffer, sr, sid });
    }

    // Ducking params
    const BASE_BG = 0.18, DUCKED_BG = 0.12, ATTACK = 0.03, RELEASE = 0.20;

    function setBgGain(target, timeConst) {
        const t = playbackCtx.currentTime;
        bgGain.gain.cancelScheduledValues(t);
        bgGain.gain.setTargetAtTime(target, t, timeConst);
    }

    function drainAudio() {
        if (!bgNode || !aiNode) { requestAnimationFrame(drainAudio); return; }

        // AI first (priority & lower latency)
        let aiPerTick = (aiStats.bufferedMs < 120) ? 3 : 1;
        while (aiPerTick-- > 0 && aiQ.length) {
            const { buf, sr, sid } = aiQ.shift();
            if (sid !== currentSid) continue;
            if (sr !== 16000) aiNode.port.postMessage({ type: 'setRate', sampleRate: sr });
            aiNode.port.postMessage({ type: 'pcm16', buffer: buf, sampleRate: sr, sid }, [buf]);
        }

        const aiTalking = (aiStats.bufferedMs || 0) > 10 || aiQ.length > 0;
        const target = aiTalking ? DUCKED_BG : BASE_BG;
        const tc = aiTalking ? ATTACK : RELEASE;
        if (bgGain && Math.abs(bgGain.gain.value - target) > 0.005) setBgGain(target, tc);

        // Background drain (quiet & steady)
        let bgPerTick = (bgStats.bufferedMs < 200) ? 2 : 1;
        while (bgPerTick-- > 0 && bgQ.length) {
            const { buf, sr, sid } = bgQ.shift();
            if (sid !== currentSid) continue;
            if (sr !== 16000) bgNode.port.postMessage({ type: 'setRate', sampleRate: sr });
            bgNode.port.postMessage({ type: 'pcm16', buffer: buf, sampleRate: sr, sid }, [buf]);
        }

        requestAnimationFrame(drainAudio);
    }

    // ------------------------ Video: playback ------------------------
    function toU8(raw) {
        if (!raw) return null;
        if (raw instanceof Uint8Array) return raw;
        if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
        if (Array.isArray(raw)) return Uint8Array.from(raw);
        if (raw?.type === 'Buffer' && Array.isArray(raw.data)) return Uint8Array.from(raw.data);
        if (raw?.buffer instanceof ArrayBuffer && typeof raw.BYTES_PER_ELEMENT === 'number') {
            return new Uint8Array(raw.buffer, raw.byteOffset || 0, raw.byteLength ?? raw.length * raw.BYTES_PER_ELEMENT);
        }
        if (typeof raw === 'string') {
            const bin = atob(raw);
            const u8 = new Uint8Array(bin.length);
            for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
            return u8;
        }
        return null;
    }

    let img = document.getElementById('ai-video');
    if (!img) {
        img = document.createElement('img');
        img.id = 'ai-video';
        img.width = 320;
        img.height = 180;
        img.style.background = '#111';
        document.body.appendChild(img);
    }

    function handleVisionFrames(frames) {
        try {
            const list = Array.isArray(frames) ? frames : [frames];
            for (const f of list) {
                const sid = (f?.sid | 0) ?? currentSid;
                if (sid !== currentSid) continue; // drop frames from prior sessions

                const raw = (f?.Jpeg ?? f?.jpeg ?? f?.data ?? f);
                const u8 = toU8(raw);
                if (!u8 || u8.byteLength === 0) continue;

                const url = URL.createObjectURL(new Blob([u8], { type: 'image/jpeg' }));
                const prev = img.src.startsWith('blob:') ? img.src : null;
                img.onload = () => { if (prev) URL.revokeObjectURL(prev); };
                img.onerror = () => { if (prev) URL.revokeObjectURL(prev); URL.revokeObjectURL(url); };
                img.src = url;
            }
        } catch (err) {
            console.error('handleVisionFrames failed:', err);
        }
    }

   


    // ---- batching cache for AudioP[] (20ms frames) ----
    const audCache = [];
    let aSeq = 0;
    let sessionT0Ms = null;
    let audioPerfOffsetMs = null;

    const capCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 48000, latencyHint: 'interactive' });
    await capCtx.audioWorklet.addModule('/pcm16k-worklet.js'); // emits {type:'frame', buffer:Int16Array, tMs:number}
    const micStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, sampleRate: 48000, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    const mic = capCtx.createMediaStreamSource(micStream);
    const pcm16k = new AudioWorkletNode(capCtx, 'pcm16k-writer', { processorOptions: { frameMs: 20 } });
    const silent = capCtx.createGain(); silent.gain.value = 0; pcm16k.connect(silent).connect(capCtx.destination);
    mic.connect(pcm16k);

    pcm16k.port.onmessage = (e) => {
        const m = e.data; if (m?.type !== 'frame') return;

        const observed = performance.now() - m.tMs;
        audioPerfOffsetMs = (audioPerfOffsetMs == null) ? observed : (0.98 * audioPerfOffsetMs + 0.02 * observed);

        const frameEndPerf = audioPerfOffsetMs + m.tMs;
        const frameStartPerf = frameEndPerf - 20;

        if (sessionT0Ms == null) sessionT0Ms = Math.round(frameStartPerf);
        const offMs = Math.round(frameStartPerf - sessionT0Ms);

        const u8 = new Uint8Array(m.buffer); // 640B (20ms @16k mono)
        audCache.push({
            Sid: currentSid,         // NEW
            T0Ms: sessionT0Ms, Seq: aSeq++,
            Sr: 16000, OffMs: offMs, DurMs: 20, Pcm16: u8
        });
    };

    // flush 100ms worth (5 frames) to AudB
    setInterval(() => {
        if (hub.state !== signalR.HubConnectionState.Connected) return;
        if (!audCache.length) return;

        const batch = audCache.splice(0, Math.min(5, audCache.length));
        hub.invoke("AudB", batch).catch(() => { });

    }, 100);

    // ---- VIDEO CAPTURE -> SEND TO HUB (binary JPEG) ----
    const ENC_W = 320, ENC_H = 180;           // keep small for low latency
    const TARGET_FPS = 14;                    // matches server drain ~70ms
    const MIN_INTERVAL = 1000 / TARGET_FPS;

    let videoEl, vCanvas, vCtx;
    let vSeq = 0;
    let encoding = false;
    let lastSendMs = 0;

    async function startVideo() {
        const ENC_W = 320, ENC_H = 180;
        const TARGET_FPS = 14, MIN_INTERVAL = 1000 / TARGET_FPS;

        const vStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: ENC_W },
                height: { ideal: ENC_H },
                frameRate: { ideal: TARGET_FPS, max: TARGET_FPS },
                facingMode: 'user'
            }
        });

        const videoEl = document.createElement('video');
        videoEl.muted = true;
        videoEl.playsInline = true;
        videoEl.srcObject = vStream;
        videoEl.hidden = true;
        document.body.appendChild(videoEl);

        await new Promise(r => videoEl.addEventListener('loadeddata', r, { once: true }));
        await videoEl.play().catch(() => { });

        const vCanvas = document.createElement('canvas');
        vCanvas.width = videoEl.videoWidth || ENC_W;
        vCanvas.height = videoEl.videoHeight || ENC_H;
        const vCtx = vCanvas.getContext('2d', { alpha: false, willReadFrequently: true });

        let vSeq = 0, encoding = false, lastSendMs = 0;

        const pump = (ts, meta) => {
            videoEl.requestVideoFrameCallback(pump);

            if (videoEl.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
            if (encoding || hub.state !== signalR.HubConnectionState.Connected) return;

            const now = performance.now();
            if (now - lastSendMs < MIN_INTERVAL) return;

            encoding = true;
            vCtx.drawImage(videoEl, 0, 0, vCanvas.width, vCanvas.height);

            vCanvas.toBlob(async (blob) => {
                try {
                    if (!blob) return;

                    const u8 = new Uint8Array(await blob.arrayBuffer());
                    const tsPerf = meta?.expectedDisplayTime ?? ts ?? performance.now();

                    if (sessionT0Ms == null) sessionT0Ms = Math.round(tsPerf);
                    const offMs = Math.round(tsPerf - sessionT0Ms);

                    hub.invoke("Vid", {
                        Sid: currentSid,         // NEW
                        T0Ms: sessionT0Ms, Seq: vSeq++,
                        OffMs: offMs, W: vCanvas.width, H: vCanvas.height, Jpeg: u8
                    }).catch(() => { });
                    lastSendMs = now;
                } finally {
                    encoding = false;
                }
            }, 'image/jpeg', 0.6);
        };

        if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) {
            videoEl.requestVideoFrameCallback(pump);
        } else {
            setInterval(() => pump(performance.now(), null), MIN_INTERVAL);
        }
    }

    function stopVideo() {
        if (videoEl?.srcObject) for (const tr of videoEl.srcObject.getTracks()) tr.stop();
        if (videoEl?.parentNode) videoEl.parentNode.removeChild(videoEl);
        videoEl = null; vCanvas = null; vCtx = null; encoding = false;
    }

    const sel = document.getElementById('ingestState');
    sel.addEventListener('change', () => {
        const state = sel.value;
        hub.invoke('SetIngestState', state);

        if (state === 'client') {
            sessionT0Ms = null;
            aSeq = 0;
            vSeq = 0;
            audCache.length = 0;
        }
    });

    document.addEventListener('click', () => { capCtx.resume().catch(() => { }); playbackCtx.resume().catch(() => { }); }, { once: true });
    var ishidden = true;
    document.getElementById("cameraToggle").addEventListener('click', () => { if (ishidden) { img.hidden = false; } else { img.hidden = true; } ishidden = !ishidden; });

    setInterval(() => hub.invoke('MuxStats').catch(() => { }), 1000);
    hub.on('MuxStats', s => console.debug('[MuxStats]', s));

    await initPlayback();
    requestAnimationFrame(drainAudio);
    startLoop();
    startVideo().catch(console.error);
})();
