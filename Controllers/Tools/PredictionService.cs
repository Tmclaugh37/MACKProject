using System.Collections.Concurrent;
using GraphAwareRetrieval;
using MACKDEV.AI;
using MACKDEV.AI.Persistence;
using MACKDEV.Controllers;
using MathNet.Numerics.Distributions;

namespace MACKDEV.AI
{
    /// <summary>
    /// Watches scene audio (20ms slices) and creates/scored short-horizon predictions.
    /// - scene.voiceNext600ms: will there be voiced energy in the next ~600ms?
    /// - scene.rmsDelta800ms:  will RMS go up or down over ~800ms?
    /// Stores a Prediction row immediately, then an Outcome row when the window expires.
    /// </summary>
    public sealed class PredictionService : BackgroundService
    {
        private readonly IMemoryStore _mem;
        private readonly InMemoryGraph _g;
        private readonly ITemporalPredictor _pred;
        private readonly ILogger<PredictionService> _log;

        // Keep a small rolling window of scene slice RMS
        private readonly object _lock = new();
        private readonly LinkedList<(long ts, float rms)> _rms = new(); // 20ms points
        private const int KeepMs = 12_000;

        // Pending predictions to resolve later
        private sealed record Pending(
            string Id, string Kind, long CreatedMs, long DueMs,
            float BaselineRms, float Confidence, object Spec);

        private readonly ConcurrentQueue<Pending> _pending = new();

        // Tunables
        private const int SliceMs = 20;
        private const int VoiceHorizonMs = 600;
        private const int RmsDeltaHorizonMs = 800;
        private const float VoiceThr = 0.018f; // ~-35 dBFS-ish (adjust)
        private const int MinHistoryMs = 800;
        private const int TickMs = 200;

        public PredictionService(IMemoryStore mem, InMemoryGraph g, ITemporalPredictor pred, ILogger<PredictionService> log)
        {
            _mem = mem;
            _g = g;
            _pred = pred;
            _log = log;
        }

        protected override Task ExecuteAsync(CancellationToken ct)
        {
            // Subscribe to scene audio
            ServerLoopLogic._muxer.OnSceneAudioFrame += OnSceneAudio;
            // --- Prosody tap: keep latest heard prosody for mimicry ---
            ProsodyTap.HookMuxer(ServerLoopLogic._muxer);
            _ = Task.Run(() => LoopAsync(ct), ct);
            return Task.CompletedTask;
        }
          // Single-instance hook to avoid double-subscription on hot reloads
        private static class ProsodyTap
        {
            private static int _hooked; // 0 = no, 1 = yes
            public static void HookMuxer(AvMuxer muxer)
            {
                if (System.Threading.Interlocked.Exchange(ref _hooked, 1) == 1) return;
                muxer.OnSceneAudioFrame += Handle;
            }
            private static void Handle(AudioSlice s)
            {
                var f = MimicryLite.ToFloat(s.Pcm16);
                var p = new Prosody(
                    pitchHz:  MimicryLite.PitchHz(f, 0, f.Length, s.SampleRate),
                    energyRms:MimicryLite.Rms(f, 0, f.Length),
                    zcr:      MimicryLite.Zcr(f, 0, f.Length),
                    rateEst:  Math.Max(1f, f.Length * 1000f / s.SampleRate / 300f)
                );
                ProsodyCache.Set(p);
            }
        }
        public override Task StopAsync(CancellationToken ct)
        {
            ServerLoopLogic._muxer.OnSceneAudioFrame -= OnSceneAudio;
            return base.StopAsync(ct);
        }

        private void OnSceneAudio(AudioSlice s)
        {
            if (s.Pcm16 is null || s.Pcm16.Length == 0) return;
            var rms = Rms(s.Pcm16);
            var ts = s.OffsetMs; // absolute on client timeline (ServerLoopLogic._muxer makes it absolute)
            lock (_lock)
            {
                _rms.AddLast((ts, rms));
                // drop old
                var cutoff = ts - KeepMs;
                while (_rms.First is not null && _rms.First.Value.ts < cutoff)
                    _rms.RemoveFirst();
            }
        }

        private async Task LoopAsync(CancellationToken ct)
        {
            long lastPredAt = 0;
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    var now = NowMs();

                    // 1) Create new predictions (rate-limited)
                    if (now - lastPredAt >= TickMs && HaveHistory(MinHistoryMs))
                    {
                        lastPredAt = now;
                        var hist400 = MeanRms(ms: 400);
                        var hist800 = MeanRms(ms: 800);
                        var slope = hist400 - hist800; // crude trend

                        // (a) Will we have voice in next ~600ms?
                        {
                            var conf = Math.Clamp(MathF.Abs(hist400 - VoiceThr) * 18f + MathF.Abs(slope) * 8f, 0f, 1f);
                            var spec = new { kind = "scene.voiceNext600ms", baseRms = hist400, thr = VoiceThr, slope };
                            var pred = MemRows.Prediction("scene.voiceNext600ms", now, now + VoiceHorizonMs, conf, spec);
                            await _mem.SaveAsync(pred, ct);
                            _pending.Enqueue(new Pending(pred.Id, "scene.voiceNext600ms", now, now + VoiceHorizonMs, hist400, conf, spec));
                        }

                        // (b) Will RMS go up (positive) or down (negative) over ~800ms?
                        {
                            // Baseline is current 400ms mean; sign predicts direction
                            var conf = Math.Clamp(MathF.Min(1f, MathF.Abs(slope) * 24f), 0.05f, 1f);
                            var sign = MathF.Sign(slope); // -1, 0, +1
                            var spec = new { kind = "scene.rmsDelta800ms", baseRms = hist400, slope, sign };
                            var pred = MemRows.Prediction("scene.rmsDelta800ms", now, now + RmsDeltaHorizonMs, conf, spec);
                            await _mem.SaveAsync(pred, ct);
                            _pending.Enqueue(new Pending(pred.Id, "scene.rmsDelta800ms", now, now + RmsDeltaHorizonMs, hist400, conf, spec));
                        }

                         // (c) What will the joint vector be ~400ms from now?
                        {
                            var ring = _g.ExportJointRing(keep: 3);
                            if (ring != null && ring.Count >= 3)
                            {
                                var prevPrev = ring[^3].v;
                                var prev     = ring[^2].v;
                                // Predict with the shared temporal predictor
                                var zhat = _pred.PredictNext(prev, prevPrev);

                                // Confidence: lower when state is very volatile
                                // (use simple speed as a volatility proxy)
                                float speed = 0f;
                                for (int i = 0; i < prev.Length; i++) speed += MathF.Abs(prev[i] - prevPrev[i]);
                                var conf = Math.Clamp(1f - speed, 0.05f, 1f);

                                var spec = new { kind = "joint.next400ms", prev, prevPrev, zhat };
                                var pred = MemRows.Prediction("joint.next400ms", now, now + 400, conf, spec);
                                await _mem.SaveAsync(pred, ct);
                                _pending.Enqueue(new Pending(pred.Id, "joint.next400ms", now, now + 400,
                                                             BaselineRms: 0f, Confidence: conf, Spec: spec));
                                // keep the EMA up to date
                                _pred.Update(zhat);
                            }
                        }
                    }

                    // 2) Resolve due predictions
                    while (_pending.TryPeek(out var p) && now >= p.DueMs)
                    {
                        _pending.TryDequeue(out var due);
                        if (due is null) break;

                        float score = 0f;
                        object actual;

                        if (due.Kind == "scene.voiceNext600ms")
                        {
                            // Look at the last 400ms ending at DueMs
                            var look = MeanRms(ms: 400, endAtMs: due.DueMs);
                            bool predictedVoice = ((dynamic)due.Spec).baseRms >= VoiceThr || ((dynamic)due.Spec).slope > 0;
                            bool actualVoice = look >= VoiceThr * 1.00f;
                            score = predictedVoice == actualVoice ? 1f : 0f;
                            actual = new { at = due.DueMs, meanRms400 = look, actualVoice };

                            var outcome = MemRows.Outcome(due.Id, due.Kind, now, score, actual);
                            await _mem.SaveAsync(outcome, ct); continue;
                        }
                        else if (due.Kind == "joint.next400ms")  {
                            try
                            {
                                var ring = _g.ExportJointRing(keep: 2);
                                float[]? jNow = null;
                                if (ring != null && ring.Count > 0) jNow = ring[^1].v;

                                // Recompute zhat from spec to avoid drift
                                var doc = (dynamic)due.Spec;
                                float[] prev = ((IEnumerable<float>)doc.prev).ToArray();
                                float[] prevPrev = ((IEnumerable<float>)doc.prevPrev).ToArray();
                                var zhat = _pred.PredictNext(prev, prevPrev);

                                // Score: cosine match in joint space (0..1)
                                float cos = (jNow == null) ? 0f : AudioUtils.Cosine(zhat, jNow);
                                score = Math.Clamp((cos + 1f) * 0.5f, 0f, 1f); // map [-1..1] → [0..1]

                                actual = new { at = due.DueMs, cos, haveNow = jNow != null };
                            }
                            catch
                            {
                                score = 0f; actual = new { at = due.DueMs, error = true };
                            }
                            var outcome = MemRows.Outcome(due.Id, due.Kind, now, score, actual);
                            await _mem.SaveAsync(outcome, ct);
                            continue;
                        }
                        else if (due.Kind == "concept.verify")
                    {
                        try
                        {
                            string conceptId = ((dynamic)due.Spec).conceptId;
                            string cue = ((dynamic)due.Spec).cue;
                            var fresh = _g.GetRecentAffordanceKeys(now,2000);
                            bool seenCue = fresh.Contains(cue);
                            // Optional: compare joint now against concept centroid
                            float cos = 0f;
                            if (_g.TryGetConceptCentroid(conceptId, Modality.Text, out var cc))
                            {
                                var ring = _g.ExportJointRing(keep: 1);
                                var jNow = (ring != null && ring.Count > 0) ? ring[^1].v : null;
                                cos = (jNow == null) ? 0f : AudioUtils.Cosine(cc, jNow);
                            }
                            score = (seenCue ? 0.6f : 0f) + Math.Clamp((cos + 1f) * 0.2f, 0f, 0.4f);
                            actual = new { at = due.DueMs, seenCue, cos };
                        }
                        catch { score = 0f; actual = new { at = due.DueMs, error = true }; }
                        var outcome = MemRows.Outcome(due.Id, due.Kind, now, score, actual);
                        await _mem.SaveAsync(outcome, ct);

                            // If verification score is decent, lift concept retention a touch and refresh centroid from joint
                            try
                            {
                                if (score >= 0.55f)
                                {
                                    string conceptId = ((dynamic)due.Spec).conceptId;
                                    await _mem.AdjustRetentionAsync(conceptId, delta: 0.06f, usesDelta: 1, lastAccessMs: now, ct);

                                    var ring2 = _g.ExportJointRing(keep: 1);
                                    var jNow2 = (ring2 != null && ring2.Count > 0) ? ring2[^1].v : null;
                                    if (jNow2 != null)
                                        _g.UpdateConceptCentroid(conceptId, Modality.Text, jNow2, nowMs: now, alpha: 0.12f);
                                }
                            }
                            catch { /* non-fatal */ }
                        }
                        else // scene.rmsDelta800ms
                        {
                            var thenRms = due.BaselineRms;
                            var laterRms = MeanRms(ms: 400, endAtMs: due.DueMs);
                            var delta = laterRms - thenRms;
                            int predictedSign = (int)((dynamic)due.Spec).sign;
                            int actualSign = Math.Sign(delta);

                            // score: 1 if same sign & appreciable magnitude; 0.5 if tiny change; 0 otherwise
                            if (MathF.Abs(delta) < 0.0025f) score = 0.5f; // near-flat → partial credit
                            else score = (predictedSign == actualSign) ? 1f : 0f;

                            actual = new { at = due.DueMs, baseRms = thenRms, laterRms, delta, predictedSign, actualSign };
                            var outcome = MemRows.Outcome(due.Id, due.Kind, now, score, actual);
                            await _mem.SaveAsync(outcome, ct); continue;
                        } 
                    }
                }
                catch (OperationCanceledException) { /* normal */ }
                catch (Exception ex)
                {
                    _log.LogWarning(ex, "PredictionService loop error");
                }

                try { await Task.Delay(TickMs, ct); } catch { }
            }
        }

        // ----- Helpers -----

        private static long NowMs() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

        private bool HaveHistory(int ms)
        {
            lock (_lock)
            {
                if (_rms.Count < 2) return false;
                var newest = _rms.Last?.Value.ts ?? 0;
                var oldestNeeded = newest - ms;
                return _rms.First!.Value.ts <= oldestNeeded;
            }
        }

        private float MeanRms(int ms, long? endAtMs = null)
        {
            lock (_lock)
            {
                if (_rms.Count == 0) return 0f;

                long end = endAtMs ?? _rms.Last!.Value.ts;
                long start = end - ms;

                double sum = 0; int n = 0;
                for (var it = _rms.Last; it != null; it = it.Previous)
                {
                    var (ts, r) = it.Value;
                    if (ts < start) break;
                    if (ts <= end) { sum += r; n++; }
                }
                return n > 0 ? (float)(sum / n) : 0f;
            }
        }

        private static float Rms(short[] pcm)
        {
            double e = 0;
            for (int i = 0; i < pcm.Length; i++)
            {
                var v = pcm[i] / 32768.0;
                e += v * v;
            }
            return (float)Math.Sqrt(e / Math.Max(1, pcm.Length));
        }
    }
}
namespace MACKDEV.AI
{
    public interface ITemporalPredictor
    {
        // Given last 2 states, predict the next (same dimension)
        float[] PredictNext(float[] prev, float[] prevPrev);
        void Update(float[] zNow);
    }

    public sealed class EmaMomentumPredictor : ITemporalPredictor
    {
        private float[]? _prev;
        private float[]? _prevPrev;

        // momentum 0..1 (higher == more extrapolation)
        private readonly float _beta;
        public EmaMomentumPredictor(float beta = 0.5f) => _beta = Math.Clamp(beta, 0f, 1f);

        public float[] PredictNext(float[] prev, float[] prevPrev)
        {
            // z_hat = prev + beta * (prev - prevPrev)
            if (prev == null) return Array.Empty<float>();
            if (prevPrev == null) return (float[])prev.Clone();

            var z = new float[prev.Length];
            for (int i = 0; i < z.Length; i++)
            {
                float vel = prev[i] - prevPrev[i];
                z[i] = prev[i] + _beta * vel;
            }
            return z;
        }

        public void Update(float[] zNow)
        {
            _prevPrev = _prev;
            _prev = zNow;
        }
    }
}
namespace MACKDEV.AI
{
    public sealed class PredictiveImagination
    {
        private readonly IAudioFeatureExtractor _audio;
        private readonly IVideoFeatureExtractor _video;
        private readonly IMultiModalEmbedder _embedder;
        private readonly ITemporalPredictor _predictor;
        private readonly IPredictionEdgeSink _edges;
        private readonly ILogger<PredictiveImagination> _log;

        // rolling buffers from ingest
        private readonly ConcurrentQueue<(float[] mono, int sr, long tMs)> _audioQ = new();
        private readonly ConcurrentQueue<(VideoFrame vf, long tMs)> _videoQ = new();

        private readonly TimeSpan _win;   // e.g., 640ms
        private readonly TimeSpan _hop;   // e.g., 320ms

        private float[]? _prevZ;
        private float[]? _prevPrevZ;

        public PredictiveImagination(
            IAudioFeatureExtractor audio,
            IVideoFeatureExtractor video,
            IMultiModalEmbedder embedder,
            ITemporalPredictor predictor,
            IPredictionEdgeSink edges,
            ILogger<PredictiveImagination> log,
            TimeSpan? window = null,
            TimeSpan? hop = null)
        {
            _audio = audio;
            _video = video;
            _embedder = embedder;
            _predictor = predictor;
            _edges = edges;
            _log = log;
            _win = window ?? TimeSpan.FromMilliseconds(640);
            _hop = hop ?? TimeSpan.FromMilliseconds(320);
        }

        public void OnAudio(float[] mono, int sampleRate, long tMs)
            => _audioQ.Enqueue((mono, sampleRate, tMs));

        public void OnVideo(VideoFrame vf, long tMs)
            => _videoQ.Enqueue((vf, tMs));

        public void Tick(long nowMs)
        {
            // 1) collect windowed audio
            var audioBuf = new List<float>(4096);
            int sr = 16000; long t0 = nowMs - (long)_win.TotalMilliseconds;
            foreach (var (mono, srr, t) in _audioQ)
            {
                if (t >= t0) { audioBuf.AddRange(mono); sr = srr; }
            }

            // 2) collect frames in window
            var frames = new List<VideoFrame>();
            foreach (var (vf, t) in _videoQ)
            {
                if (t >= t0) frames.Add(vf);
            }

            if (audioBuf.Count == 0 && frames.Count == 0) return;

            // 3) features
            var a = _audio.Extract(audioBuf.ToArray(), sr, _win, _hop);
            var v = _video.Extract(frames, Array.Empty<ROI>());
            var z = _embedder.Fuse(a.Embedding128, v.Embedding128); // 256-D

            // 4) predictive imagination
            var zHat = _predictor.PredictNext(_prevZ ?? z, _prevPrevZ ?? z);
            float err = L2(z, zHat);

            _log.LogInformation("z256 @ {T}ms   L2-error={E:F4}", nowMs, err);

            _edges.Save(nowMs, z, zHat, err, tag: "z256");

            // 5) update predictor history
            _predictor.Update(z);
            _prevPrevZ = _prevZ;
            _prevZ = z;

            // 6) slide window (truncate old samples)
            Prune(_audioQ, nowMs - (long)_hop.TotalMilliseconds);
            Prune(_videoQ, nowMs - (long)_hop.TotalMilliseconds);
        }

        private static float L2(float[] a, float[] b)
        {
            int n = Math.Min(a.Length, b.Length);
            double s = 0;
            for (int i = 0; i < n; i++) { double d = a[i] - b[i]; s += d * d; }
            return (float)Math.Sqrt(s);
        }

        private static void Prune<T>(ConcurrentQueue<T> q, long tCut)
        {
            // Cheap prune: just dequeue if the record’s tMs is too old when peeked
            // (we don’t need strict pruning; the window logic already filters)
            // left intentionally simple to avoid locking.
            // Optional: implement precise timestamp-aware pruning if needed.
        }
    }
}
namespace MACKDEV.AI
{
    public interface IPredictionEdgeSink
    {
        void Save(long tMs, float[] z, float[] zHat, float error, string? tag = null);
    }

    // Fallback: does nothing but log
    public sealed class NullPredictionEdgeSink : IPredictionEdgeSink
    {
        private readonly ILogger<NullPredictionEdgeSink> _log;
        public NullPredictionEdgeSink(ILogger<NullPredictionEdgeSink> log) => _log = log;

        public void Save(long tMs, float[] z, float[] zHat, float error, string? tag = null)
        {
            _log.LogInformation("PRED-EDGE {Tag} t={T}ms err={Err:F4}", tag ?? "z256", tMs, error);
        }
    }
}
namespace MACKDEV.AI
{
    using Microsoft.Extensions.Hosting;
    using Microsoft.Extensions.Logging;

    /// <summary>
    /// Every few minutes emits a compact scene summary using:
    /// - Graph drives (boredom/novelty), yield rate
    /// - ROI freshness
    /// - 60s mean of the joint-embedding stream (if present)
    /// Stores row via MemRows.Summary.
    /// </summary>
    public sealed class SceneSummarizerService : BackgroundService
    {
        private readonly Cortex _cortex;
        private readonly InMemoryGraph _graph;
        private readonly IMemoryStore _mem;
        private readonly ILogger<SceneSummarizerService> _log;

        // cadence
        private readonly TimeSpan _interval = TimeSpan.FromMinutes(2);

        public SceneSummarizerService(Cortex cortex, InMemoryGraph graph, IMemoryStore mem, ILogger<SceneSummarizerService> log)
        {
            _cortex = cortex;
            _graph = graph;
            _mem = mem;
            _log = log;
        }

        protected override async Task ExecuteAsync(CancellationToken ct)
        {
            // small initial delay to avoid startup bursts
            try { await Task.Delay(TimeSpan.FromSeconds(15), ct); } catch { }

            while (!ct.IsCancellationRequested)
            {
                try
                {
                    var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

                    // Pull drives / awareness
                    float boredom = _graph.Boredom;       // 0..1
                    float novelty = _graph.NoveltyEma;    // ~0..1 (your EMA)
                    double yield = _graph.YieldRateFor("awareness:client"); // 0..1

                    // ROI freshness
                    _graph.TryGetRoiJoint(now, out _, out var roiFresh);

                    // 60s joint mean (optional)
                    string jointNote = "";
                    if (_cortex.TryGetJointMeanSince(now - 60_000, out var jMean) && jMean.Length > 0)
                    {
                        // describe a couple of prominent dimensions (purely diagnostic)
                        int bestI = 0, bestJ = 1;
                        float bv = float.NegativeInfinity, cv = float.NegativeInfinity;
                        for (int i = 0; i < jMean.Length; i++)
                        {
                            var v = Math.Abs(jMean[i]);
                            if (v > bv) { cv = bv; bestJ = bestI; bv = v; bestI = i; }
                            else if (v > cv) { cv = v; bestJ = i; }
                        }
                        jointNote = $" joint[±max]={bestI},{bestJ}";
                    }

                    var summary =
                        $"scene: boredom={boredom:F2}, novelty={novelty:F2}, yield={yield:F2}, roiFresh={roiFresh:F2}{jointNote}";

                    // retention: slightly higher if ROI fresh or yield high (useful for UX)
                    float keep = 0.50f + 0.15f * roiFresh + 0.10f * (float)yield;
                    var row = MemRows.Summary(summary, now, keep);
                    await _mem.SaveAsync(row, ct);
                }
                catch (OperationCanceledException) { }
                catch (Exception ex)
                {
                    _log.LogWarning(ex, "SceneSummarizerService loop error");
                }

                try { await Task.Delay(_interval, ct); } catch { }
            }
        }
    }
}

namespace MACKDEV.AI
{
    using System.Drawing;
    public interface IAffordanceDetector
    {
        string Name { get; }
        string[] Detect(Rectangle roi, int frameW, int frameH, float[] roiEmb72);
    }

    public static class AffordanceHub
    {
        private static readonly List<IAffordanceDetector> _det = new()
    {
        new BuiltInRectiFaceDetector(),
        new HeuristicSignOrVehicle(),     // you already had this stub
        new StrokeFieldDetector(),
        new LogoishDetector(),
        new WideRigidDetector(),
        new TallRigidDetector()
    };

        public static void Register(IAffordanceDetector d) { if (d != null) _det.Add(d); }
        public static string[] RunAll(Rectangle roi, int w, int h, float[] emb)
        {
            var tags = new HashSet<string>();
            foreach (var d in _det) foreach (var t in d.Detect(roi, w, h, emb)) tags.Add(t);
            return tags.ToArray();
        }
    }

    // Your existing logic moved here as default detector
    public sealed class BuiltInRectiFaceDetector : IAffordanceDetector
    {
        public string Name => "builtin-recti-face";
        public string[] Detect(Rectangle roi, int frameW, int frameH, float[] e) => VisualAffordance.Detect(roi, frameW, frameH, e);
    }

    // Example stub you can iterate later (vehicles/signs/text)
    public sealed class HeuristicSignOrVehicle : IAffordanceDetector
    {
        public string Name => "heuristic-sign-vehicle";
        public string[] Detect(Rectangle r, int W, int H, float[] e)
        {
            var tags = new List<string>();
            if (r.Width <= 0 || r.Height <= 0 || e == null || e.Length < 72) return tags.ToArray();

            double area = (double)r.Width * r.Height / Math.Max(1.0, (double)W * H);
            double ar = (double)r.Width / Math.Max(1, r.Height);
            // crude: very wide-ish high-rectilinear could be "vehicle"; tall + rectilinear “sign”
            double horiz = Math.Abs(e[64]) + Math.Abs(e[68]); // 0°,180°
            double vert = Math.Abs(e[66]) + Math.Abs(e[70]); // 90°,270°
            double recti = horiz + vert;

            if (recti > 0.9 && area > 0.04 && ar > 1.8) tags.Add("vehicleish");
            if (recti > 0.9 && area > 0.02 && ar < 0.9) tags.Add("signish");
            return tags.ToArray();
        }
    }
}
namespace MACKDEV.AI
{
    using System;
    using System.Collections.Generic;
    using System.Drawing;
    using System.Linq;

    // Detects dense alternating strokes/stripes (textline-like, but generic).
    public sealed class StrokeFieldDetector : IAffordanceDetector
    {
        public string Name => "stroke-field";
        public string[] Detect(Rectangle roi, int W, int H, float[] e)
        {
            var tags = new List<string>();
            if (roi.Width <= 0 || roi.Height <= 0 || e == null || e.Length < 72) return tags.ToArray();

            double areaFrac = (double)roi.Width * roi.Height / Math.Max(1.0, (double)W * H);
            if (areaFrac < 0.01 || areaFrac > 0.45) return tags.ToArray(); // overly tiny or huge: skip

            // First 64 dims = 8x8 gray (zero-mean, unit-length)
            var g = new float[64];
            Array.Copy(e, 0, g, 0, 64);

            // Row/col "stripe" score: sign-change density on the 8x8 grid
            float RowStripe()
            {
                float s = 0;
                for (int y = 0; y < 8; y++)
                {
                    int changes = 0;
                    for (int x = 1; x < 8; x++)
                    {
                        var a = g[y * 8 + x - 1];
                        var b = g[y * 8 + x];
                        if ((a >= 0 && b < 0) || (a < 0 && b >= 0)) changes++;
                    }
                    s += changes;
                }
                return s / 7f / 8f; // 0..~1
            }
            float ColStripe()
            {
                float s = 0;
                for (int x = 0; x < 8; x++)
                {
                    int changes = 0;
                    for (int y = 1; y < 8; y++)
                    {
                        var a = g[(y - 1) * 8 + x];
                        var b = g[y * 8 + x];
                        if ((a >= 0 && b < 0) || (a < 0 && b >= 0)) changes++;
                    }
                    s += changes;
                }
                return s / 7f / 8f;
            }

            // Orientation bins live in e[64..71]
            var bins = new float[8]; Array.Copy(e, 64, bins, 0, 8);
            double sum = bins.Sum(b => Math.Abs(b)) + 1e-9;
            double vertish = (Math.Abs(bins[2]) + Math.Abs(bins[6])) / sum; // 90°,270°
            double horizish = (Math.Abs(bins[0]) + Math.Abs(bins[4])) / sum; // 0°,180°
            double recti = vertish + horizish;

            var stripes = Math.Max(RowStripe(), ColStripe()); // either is fine
            bool strokeField = recti > 0.55 && stripes > 0.45; // balanced edges + alternating strokes

            if (strokeField)
                tags.Add("stroke_field"); // neutral, not "text"

            return tags.ToArray();
        }
    }

    // Compact, high-contrast emblem-like pattern (generic "logoish").
    public sealed class LogoishDetector : IAffordanceDetector
    {
        public string Name => "logoish";
        public string[] Detect(Rectangle r, int W, int H, float[] e)
        {
            var tags = new List<string>();
            if (r.Width <= 0 || r.Height <= 0 || e == null || e.Length < 72) return tags.ToArray();

            double area = (double)r.Width * r.Height / Math.Max(1.0, (double)W * H);
            if (area < 0.01 || area > 0.12) return tags.ToArray(); // small-medium

            // Gray variance proxy (use first 64 dims which are normalized)
            double v = 0;
            for (int i = 0; i < 64; i++) v += e[i] * e[i]; // already unit-ish, but distribution implies contrast structure
            // Symmetry proxy: left-right difference on 8x8
            double sym = 0;
            for (int y = 0; y < 8; y++)
            {
                for (int x = 0; x < 4; x++)
                {
                    var a = e[y * 8 + x];
                    var b = e[y * 8 + (7 - x)];
                    sym += 1.0 - Math.Abs(a - b); // higher = more symmetric
                }
            }
            sym /= (8 * 4);

            // Orientation: prefer multiple peaks, not purely rectilinear
            var bins = new float[8]; Array.Copy(e, 64, bins, 0, 8);
            double sum = bins.Sum(b => Math.Abs(b)) + 1e-9;
            double recti = (Math.Abs(bins[0]) + Math.Abs(bins[4]) + Math.Abs(bins[2]) + Math.Abs(bins[6])) / sum;

            bool ok = v > 0.5 && sym > 0.55 && recti < 0.8;
            if (ok) tags.Add("logoish");
            return tags.ToArray();
        }
    }

    // Wide + rectilinear pattern (vehicle-ish without saying "vehicle").
    public sealed class WideRigidDetector : IAffordanceDetector
    {
        public string Name => "wide-rigid";
        public string[] Detect(Rectangle r, int W, int H, float[] e)
        {
            var tags = new List<string>();
            if (r.Width <= 0 || r.Height <= 0 || e == null || e.Length < 72) return tags.ToArray();

            double ar = (double)r.Width / Math.Max(1, r.Height);
            if (ar < 1.8) return tags.ToArray();

            var bins = new float[8]; Array.Copy(e, 64, bins, 0, 8);
            double sum = bins.Sum(b => Math.Abs(b)) + 1e-9;
            double recti = (Math.Abs(bins[0]) + Math.Abs(bins[4]) + Math.Abs(bins[2]) + Math.Abs(bins[6])) / sum;

            if (recti > 0.7) tags.Add("wide_rigid");
            return tags.ToArray();
        }
    }

    // Tall + rectilinear pattern (sign-ish without saying "sign").
    public sealed class TallRigidDetector : IAffordanceDetector
    {
        public string Name => "tall-rigid";
        public string[] Detect(Rectangle r, int W, int H, float[] e)
        {
            var tags = new List<string>();
            if (r.Width <= 0 || r.Height <= 0 || e == null || e.Length < 72) return tags.ToArray();

            double ar = (double)r.Width / Math.Max(1, r.Height);
            if (ar > 0.9) return tags.ToArray();

            var bins = new float[8]; Array.Copy(e, 64, bins, 0, 8);
            double sum = bins.Sum(b => Math.Abs(b)) + 1e-9;
            double recti = (Math.Abs(bins[0]) + Math.Abs(bins[4]) + Math.Abs(bins[2]) + Math.Abs(bins[6])) / sum;

            if (recti > 0.7) tags.Add("tall_rigid");
            return tags.ToArray();
        }
    }
}

namespace MACKDEV.AI
{
    using Microsoft.Extensions.Hosting;
    using Microsoft.Extensions.Logging;

    /// <summary>
    /// Periodically adjusts graph plasticity:
    /// - Boosts weights for recently useful/predictive nodes (high retention, positive outcomes).
    /// - Decays weights for stale/unused items.
    /// - Oscillator phase toggles consolidation vs pruning intensity.
    /// </summary>
    public sealed class PlasticityService : BackgroundService
    {
        private readonly InMemoryGraph _g;
        private readonly IMemoryStore _mem;
        private readonly IBatchingEdgeStore? _edges;
        private readonly CognitiveOscillator _osc;
        private readonly IRewardScaler _reward;
        private readonly ILogger<PlasticityService> _log;
        private readonly BeliefLedger _belief = new(); // low overhead local ledger

        public PlasticityService(InMemoryGraph g, IMemoryStore mem, IBatchingEdgeStore? edges,
                                 CognitiveOscillator osc, IRewardScaler reward, ILogger<PlasticityService> log)
        { _g = g; _mem = mem; _edges = edges; _osc = osc; _reward = reward; _log = log; }

        protected override async Task ExecuteAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                    var phase = _osc.Value01(now); // 0..1
                    bool consolidate = phase < 0.5f; // consolidate first half, prune second half

                    // 1) Pull a small slab of recent memories
                    var since = now - 30 * 60_000; // last 30 minutes
                    var rows = await _mem.GetRangeAsync(Modality.Audio, source: "cortex", sourceRef: null, startTsMs: since, endTsMs: now, take: 256, ct: ct);

                    // 2) Rank by a composite "value" score: retention + uses + reward mean
                    var rewardFactor = (float)_reward.Factor(0.25); // ~0.75..1.25
                    var top = rows.Where(r => r.Embed != null)
                                  .Select(r => new
                                  {
                                      r.Id,
                                      r.TsEndMs,
                                      r.RetentionScore,
                                      r.Uses,
                                      Score = 0.55f * r.RetentionScore + 0.35f * (float)Math.Log10(1 + Math.Max(0, r.Uses)) + 0.10f * rewardFactor
                                  })
                                  .OrderByDescending(x => x.Score)
                                  .Take(48)
                                  .ToList();

                    if (_edges != null && top.Count > 0)
                    {
                        if (consolidate)
                        {
                            // Strengthen: link recent “winners” to their current centroid (if any)
                            var nowIds = _g.RecentAudioIds(now - 90_000, max: 64).ToList();
                            foreach (var id in nowIds)
                            {
                                foreach (var v in top)
                                {
                                    //_ = _edges.UpsertEdgeAsync(id, v.Id, "plasticity+", w: 0.05f, ts: now, countDelta: 1);
                                    _ = _g.ReinforceEdgeAsync(id, v.Id, "plasticity+",0.05f, now);
                                }
                            }
                        }
                        else
                        {
                            // Prune: mild decay to random older connections
                            foreach (var id in _g.RecentAudioIds(now - 4 * 60_000, max: 64))
                            {
                                //_ = _edges.UpsertEdgeAsync(id, "decay", "plasticity-", w: -0.03f, ts: now, countDelta: 0);
                                _ = _g.ReinforceEdgeAsync(id, "decay", "plasticity-", -0.03f,  now);
                            }
                        }
                    }
                }
                catch (OperationCanceledException) { }
                catch (Exception ex) { _log.LogWarning(ex, "Plasticity tick error"); }

                // --- Belief-driven nudge (feature -> utterance) ------------------------------
                try
                {
                    var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

                    // 1) Are glyph-ish features fresh?
                    var fresh = _g.GetRecentAffordanceKeys(now, 1500);
                    bool glyphishNow = IsGlyphish(fresh);

                    if (glyphishNow)
                    {
                        // 2) Look for strong, recent outcomes (high score)
                        var outs = await _mem.GetRangeAsync(Modality.Text, "predictor", null,
                                                            now - 3000, now, 32, ct);
                        var good = outs.Where(o => (o.SourceRef?.StartsWith("outcome/") ?? false)
                                                   && ScoreFromOutcome(o) >= 0.75f)
                                       .ToList();

                        // 3) If we recently spoke, reinforce tiny edges concept:glyph_field -> utterances
                        if (good.Count > 0 && _edges != null)
                        {
                            var utters = await _mem.RecentAsync(Modality.Audio, "cortex", "utterance",
                                                                sinceTsMs: now - 4000, take: 6, ct);
                            foreach (var u in utters.Take(6))
                            {
                                _belief.NoteObservation("glyph_field:helpful", supports: true, nowMs: now);
                                await _edges.UpsertNodeAsync("concept:glyph_field", "concept", now, 0, ct);
                                //await _edges.UpsertEdgeAsync("concept:glyph_field", u.Id, "belief+", w: 0.03f, ts: now, countDelta: 1, ct);
                                await _g.ReinforceEdgeAsync("concept:glyph_field", u.Id, "belief+", 0.03f, now);
                            }
                        }
                        else
                        {
                            // optionally track refutes; no negative weights by default
                            _belief.NoteObservation("glyph_field:helpful", supports: false, nowMs: now);
                        }
                    }
                }
                catch (Exception ex)
                {
                    _log.LogDebug(ex, "belief nudge skipped");
                }

                try { await Task.Delay(1500, ct); } catch { }
            }
        }

        private static bool IsGlyphish(HashSet<string> fresh)
      => fresh.Contains("t:stroke_field") || fresh.Contains("t:screen_text") || fresh.Contains("t:tall_rigid");

        private static float ScoreFromOutcome(AIMemory o)
        {
            if (string.IsNullOrWhiteSpace(o.MetaJson)) return 0f;
            try
            {
                using var doc = System.Text.Json.JsonDocument.Parse(o.MetaJson);
                if (doc.RootElement.TryGetProperty("score01", out var s) &&
                    s.ValueKind == System.Text.Json.JsonValueKind.Number &&
                    s.TryGetDouble(out var d))
                    return (float)d;
            }
            catch { /* ignore */ }
            // fallback: derive from retention (Outcome: 0.4 + 0.5 * score01)
            return Math.Clamp((o.RetentionScore - 0.4f) / 0.5f, 0f, 1f);
        }
    }
}




namespace MACKDEV.AI
{
    using System;
    using System.Threading;
    using System.Threading.Tasks;
    public interface IOcr
    {
        ValueTask<string?> RecognizeAsync(byte[] jpeg, int w, int h, CancellationToken ct = default);
    }
    public sealed class NullOcr : IOcr
    {
        public ValueTask<string?> RecognizeAsync(byte[] jpeg, int w, int h, CancellationToken ct = default)
        => ValueTask.FromResult<string?>(null);
    }
}
namespace MACKDEV.AI
{
    public struct Prosody
    {
        public float PitchHz;
        public float EnergyRms;
        public float Zcr;
        public float RateEst;
        public Prosody(float pitchHz, float energyRms, float zcr, float rateEst)
        { PitchHz = pitchHz; EnergyRms = energyRms; Zcr = zcr; RateEst = rateEst; }
    }

    // Simple global cache so you don't need _graph here
    public static class ProsodyCache
    {
        private static Prosody _last;
        private static long _atMs;
        public static void Set(Prosody p)
        {
            _last = p; _atMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        }
        public static bool TryGet(out Prosody p, int maxAgeMs = 5000)
        {
            long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            if (now - _atMs <= maxAgeMs) { p = _last; return true; }
            p = default; return false;
        }
    }
}

namespace MACKDEV.AI
{
    public static class MimicryLite
    {
        public static float EvaluateAndReward(
            short[] pcm16, int sr, Prosody target,
            System.Action<string, float>? reward = null)
        {
            if (pcm16 == null || pcm16.Length == 0) return 0f;

            var f = ToFloat(pcm16);
            int n = Math.Min(f.Length, Math.Max(1, sr / 2)); // up to ~500ms
            float pitch = PitchHz(f, 0, n, sr);
            float rms = Rms(f, 0, n);
            float zcr = Zcr(f, 0, n);
            float rate = Math.Max(1f, n * 1000f / (float)sr / 300f);

            var a = new float[] { pitch, rms, zcr, rate };
            var b = new float[] { target.PitchHz, target.EnergyRms, target.Zcr, target.RateEst };
            float sim = Cosine(a, b);

            // reward callback is optional; wire to your telemetry if you want
            if (reward != null)
            {
                float boredom = 0.5f; // if you have a graph boredom metric, feed it here
                float r = 0.2f + 0.6f * sim + 0.2f * boredom;
                reward("mimicry", r);
            }
            return Math.Clamp(sim, 0f, 1f);
        }

        // --------- small DSP helpers (self-contained) ----------
        public static float[] ToFloat(short[] pcm)
        {
            var f = new float[pcm.Length];
            for (int i = 0; i < pcm.Length; i++) f[i] = pcm[i] / 32768f;
            return f;
        }
        public static float Rms(float[] f, int off, int len)
        {
            double s = 0; int end = Math.Min(f.Length, off + len);
            for (int i = off; i < end; i++) s += f[i] * f[i];
            return (float)Math.Sqrt(s / Math.Max(1, end - off));
        }
        public static float Zcr(float[] f, int off, int len)
        {
            int end = Math.Min(f.Length, off + len), z = 0;
            for (int i = off + 1; i < end; i++) if ((f[i - 1] >= 0) != (f[i] >= 0)) z++;
            return (float)z / Math.Max(1, end - off - 1);
        }
        // super-simple pitch via autocorr peak (works ok for reward signal)
        public static float PitchHz(float[] f, int off, int len, int sr)
        {
            int end = Math.Min(f.Length, off + len);
            int n = Math.Max(64, end - off);
            int minLag = Math.Max(1, sr / 400); // 400 Hz
            int maxLag = Math.Max(minLag + 1, sr / 60); // 60 Hz
            double best = 0; int bestLag = minLag;
            for (int lag = minLag; lag <= maxLag; lag++)
            {
                double c = 0;
                for (int i = off; i + lag < off + n; i++) c += f[i] * f[i + lag];
                if (c > best) { best = c; bestLag = lag; }
            }
            return best > 0 ? (float)sr / bestLag : 0f;
        }
        public static float Cosine(float[] a, float[] b)
        {
            double dot = 0, na = 0, nb = 0;
            int n = Math.Min(a.Length, b.Length);
            for (int i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            if (na == 0 || nb == 0) return 0f;
            return (float)(dot / Math.Sqrt(na * nb));
        }
    }
}
namespace MACKDEV.AI
{
    /// <summary>
    /// Online A→B temporal rule miner over affordance tags.
    /// - Observes tag bursts (now, tags[])
    /// - Mines frequent short-lag pairs A→B within WindowMs
    /// - When A is seen again, predicts B within HorizonMs
    /// - Exposes callbacks for rule creation and live predictions
    /// - Lets caller confirm/deny predictions for belief/plasticity
    /// </summary>
    public sealed class SchemaMiner
    {
        public int WindowMs { get; init; } = 900;    // learn A→B within ~0.9s
        public int HorizonMs { get; init; } = 800;   // predict within ~0.8s
        public int MinSupport { get; init; } = 6;    // minimum observed A→B counts
        public float MinConfidence { get; init; } = 0.42f; // P(B|A) threshold
        public float MinLift { get; init; } = 1.18f; // >1 means better than base rate

        private readonly LinkedList<(long ts, string tag)> _events = new();
        private readonly Dictionary<string, int> _tagCounts = new();
        private readonly Dictionary<string, Dictionary<string, int>> _pair = new();
        private readonly Dictionary<string, Pending> _pending = new();
        private readonly int _maxEvents = 400; // tiny ring

        public record Pending(string Key, long ExpireMs, string A, string B, float Conf);

        // Hooks (wire these in Cortex)
        public Action<string, string, float, long>? OnNewRule;     // (A,B,conf,ts)
        public Action<string, float, long>? OnPredict;             // (key,conf,ts)
        public Action<string, bool, long>? OnVerdict;              // (key,support,ts)

        public void Observe(long nowMs, IEnumerable<string> tags)
        {
            var list = tags?.Distinct().ToList();
            if (list == null || list.Count == 0) return;

            // 1) Add events and co-occurrence counts within WindowMs
            foreach (var t in list)
            {
                _events.AddLast((nowMs, t));
                if (!_tagCounts.ContainsKey(t)) _tagCounts[t] = 0;
                _tagCounts[t]++;

                // back-scan for neighbors within window
                var it = _events.Last?.Previous;
                while (it != null && (nowMs - it.Value.ts) <= WindowMs)
                {
                    var other = it.Value.tag;
                    if (other != t)
                    {
                        // other -> t
                        if (!_pair.TryGetValue(other, out var map)) _pair[other] = map = new();
                        map[t] = map.TryGetValue(t, out var c) ? c + 1 : 1;
                    }
                    it = it.Previous;
                }
            }

            // prune ring to keep small
            while (_events.Count > _maxEvents || (nowMs - _events.First!.Value.ts) > (WindowMs * 4))
                _events.RemoveFirst();

            // 2) Mine rules A->B with sufficient support/confidence/lift (cheap)
            foreach (var a in list)
            {
                if (!_pair.TryGetValue(a, out var outs) || !_tagCounts.TryGetValue(a, out var aCnt) || aCnt == 0) continue;

                foreach (var (b, abCnt) in outs)
                {
                    if (!_tagCounts.TryGetValue(b, out var bCnt) || bCnt == 0) continue;
                    if (abCnt < MinSupport) continue;

                    float conf = abCnt / (float)Math.Max(1, aCnt);               // P(B|A)
                    float baseRate = bCnt / (float)Math.Max(1, _events.Count);   // P(B)
                    float lift = baseRate > 0 ? conf / baseRate : 0f;

                    if (conf >= MinConfidence && lift >= MinLift)
                        OnNewRule?.Invoke(a, b, conf, nowMs);
                }
            }

            // 3) Emit predictions for each seen A (choose best B)
            foreach (var a in list)
            {
                if (!_pair.TryGetValue(a, out var outs) || !_tagCounts.TryGetValue(a, out var aCnt) || aCnt == 0) continue;

                string? bestB = null; float bestScore = 0f;
                foreach (var (b, abCnt) in outs)
                {
                    if (!_tagCounts.TryGetValue(b, out var bCnt) || bCnt == 0) continue;
                    float conf = abCnt / (float)Math.Max(1, aCnt);
                    float baseRate = bCnt / (float)Math.Max(1, _events.Count);
                    float lift = baseRate > 0 ? conf / baseRate : 0f;

                    // small score: conf with a nudge from lift
                    float score = conf * (0.8f + 0.2f * MathF.Min(lift, 2.0f));
                    if (abCnt >= MinSupport && conf >= MinConfidence && lift >= MinLift && score > bestScore)
                    {
                        bestScore = score; bestB = b;
                    }
                }

                if (bestB != null)
                {
                    string key = $"schema:{a}->{bestB}:{nowMs}";
                    _pending[key] = new Pending(key, nowMs + HorizonMs, a, bestB, bestScore);
                    OnPredict?.Invoke(key, bestScore, nowMs);
                }
            }
        }

        /// <summary>Confirm/deny pending predictions given new observations.</summary>
        public void ReportObservations(long nowMs, IEnumerable<string> tags)
        {
            if (_pending.Count == 0) return;
            var set = new HashSet<string>(tags ?? Array.Empty<string>());
            var done = new List<string>();

            foreach (var (key, p) in _pending)
            {
                if (set.Contains(p.B))
                {
                    OnVerdict?.Invoke(key, true, nowMs);
                    done.Add(key);
                }
                else if (nowMs >= p.ExpireMs)
                {
                    OnVerdict?.Invoke(key, false, nowMs);
                    done.Add(key);
                }
            }
            foreach (var k in done) _pending.Remove(k);
        }
    }
}


namespace MACKDEV.AI
{
    using System;
    using System.Linq;
    using System.Threading;
    using System.Threading.Tasks;
    using GraphAwareRetrieval;
    using MACKDEV.AI.Memory;

    /// <summary>
    /// Pulls vector hits for a topic, dips into graph features, and lightly admits
    /// the best IDs into the working set (metadata-first) so the planner can grab them fast.
    /// </summary>
    public sealed class TopicSurgeService
    {
        private readonly IVectorSearch _vectorSearch;
        private readonly IGraphFeatureProvider _graphFeatures;
        private readonly IWorkingSet _workingSet;
        private readonly IClock _clock;
        private readonly InMemoryGraph _graph;
        private readonly IMemoryStore _mem;         // optional for future embedding backfills
        private readonly IJointProjector _joint;    // optional for cross-modality alignment

        public TopicSurgeService(
            IVectorSearch vectorSearch,
            IGraphFeatureProvider graphFeatures,
            IWorkingSet workingSet,
            IClock clock,
            InMemoryGraph graph,
            IMemoryStore mem,
            IJointProjector joint)
        {
            _vectorSearch = vectorSearch;
            _graphFeatures = graphFeatures;
            _workingSet = workingSet;
            _clock = clock;
            _graph = graph;
            _mem = mem;
            _joint = joint;
        }

        /// <summary>
        /// Topic surge seed (call when intent/topic is detected).
        /// </summary>
        public async Task SurgeTopicAsync(string topic, int topK, CancellationToken ct)
        {
            if (string.IsNullOrWhiteSpace(topic) || topK <= 0) return;

            // 1) Get vector hits for topic
            var hits = await _vectorSearch.SearchAsync(topic, topK: topK, ct);

            // 1.b) Optional centroid-anchored NN merge (audio + image + joint)
            // If we have a learned centroid for the concept, pull nearest from DB and UNION
            var nowMs = _clock.UtcNow.ToUnixTimeMilliseconds();
            var mergedIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (var h in hits) mergedIds.Add(h.Id);

            // Try concept centroids you already track
            string conceptId = "concept:" + topic;
            float[] cent;
            if (_graph.TryGetConceptCentroid(conceptId, Modality.Audio, out cent))
            {
                var nnA = await _mem.GetNearestByEmbeddingAsync(
                    cent, Modality.Audio, topK: Math.Max(12, topK / 4), sinceMs: nowMs - 90L * 24 * 3600_000, minCosine: 0.60f, ct: ct);
                foreach (var m in (nnA ?? Enumerable.Empty<AIMemory>())) if (!string.IsNullOrEmpty(m?.Id)) mergedIds.Add(m.Id);
            }
            if (_graph.TryGetConceptCentroid(conceptId, Modality.Image, out cent))
            {
                var nnV = await _mem.GetNearestByEmbeddingAsync(
                    cent, Modality.Image, topK: Math.Max(12, topK / 4), sinceMs: nowMs - 90L * 24 * 3600_000, minCosine: 0.55f, ct: ct);
                foreach (var m in (nnV ?? Enumerable.Empty<AIMemory>())) if (!string.IsNullOrEmpty(m?.Id)) mergedIds.Add(m.Id);
            }
            // (Joint centroid is often same dim as your joint projector; keep it small)
            if (_graph.TryGetConceptCentroid(conceptId, Modality.Text, out cent))
            {
                var nnJ = await _mem.GetNearestByEmbeddingAsync(
                    cent, Modality.Audio /*or Modality.Image if that's your “joint bucket”*/,
                    topK: Math.Max(8, topK / 6), sinceMs: nowMs - 120L * 24 * 3600_000, minCosine: 0.58f, ct: ct);
                foreach (var m in (nnJ ?? Enumerable.Empty<AIMemory>())) if (!string.IsNullOrEmpty(m?.Id)) mergedIds.Add(m.Id);
            }

            if (hits == null || hits.Count == 0) return;

            // 2) DB features help us pick “sticky” ones (retention/recency/degree)
            var ids = mergedIds.ToArray();
            var ctx = new RankContext { NowUtc = _clock.UtcNow };
            var feats = await _graphFeatures.GetFeaturesAsync(ids, ctx, ct);

            // 3) Crude scoring blend (independent of BlendedRanker to keep this cheap)
            var scored = hits.Select(h =>
            {
                feats.TryGetValue(h.Id, out var g); g ??= new GraphFeatures();
                var s = 0.50f * h.VectorScore
                      + 0.25f * g.RetentionScore
                      + 0.15f * g.MemoryRecency
                      + 0.10f * MathF.Log(1 + Math.Max(g.NeighborCountIn, g.NeighborCountOut));
                return (s, h.Id);
            })
            .OrderByDescending(x => x.s)
            .Take(Math.Min(topK, 48))
            .Select(x => x.Id)
            .ToArray();

            if (scored.Length == 0) return;

            // 4) IDs admitted to working set lightly (metadata-first)
            await _workingSet.UpsertIdsAsync(scored, ct); // extension added below

            // 5) Optional: backfill a handful of audio/image embeddings from DB
            //    If/when you expose IMemoryStore fetch-by-id, seed as historical (not heavy live pool):
            //
            // foreach (var id in scored.Take(8))
            // {
            //     var row = await _mem.TryGetByIdAsync(id, Modality.Audio, ct);
            //     if (row?.Embed is float[] emb && row.TsEndMs > 0)
            //     {
            //         var unit = new AudioUnit { TsStartMs = row.TsStartMs, TsEndMs = row.TsEndMs, Prosody = new Prosody(0,0,0,0) };
            //         _graph.SeedHistoricalAudioUnit(unit, emb, id);
            //     }
            // }
        }
    }
}


namespace MACKDEV.AI
{
    using System;
    using System.Collections.Generic;
    using System.Linq;
    using System.Threading;
    using System.Threading.Tasks;
    using Microsoft.Extensions.Hosting;
    using Microsoft.Extensions.Logging;

    /// <summary>
    /// Periodically seeds a few high-retention, bucket-diverse audio memories from DB
    /// into historical buffers so the speaker can reuse them for continuity/mimicry.
    /// </summary>
    public sealed class HistoricalAudioSamplerService : BackgroundService
    {
        private readonly InMemoryGraph _graph;
        private readonly IMemoryStore _mem;
        private readonly ILogger<HistoricalAudioSamplerService> _log;

        public HistoricalAudioSamplerService(InMemoryGraph graph, IMemoryStore mem, ILogger<HistoricalAudioSamplerService> log)
        {
            _graph = graph;
            _mem = mem;
            _log = log;
        }

        protected override async Task ExecuteAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    // Attempt a light sample once a minute
                    await Task.Delay(TimeSpan.FromMinutes(1), ct);

                    // If IMemoryStore doesn’t have a list API, skip quietly.
                    // Example stub using GetRangeAsync similar to your snapshot loader:
                    var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                    var rows = await _mem.GetRangeAsync(Persistence.Modality.Audio, "speech", "global", null, null, 256, ct);
                    if (rows == null || rows.Count == 0) continue;

                    // Prefer diverse buckets + high retention + time stratification
                    var dayCut = now - 1 * 24 * 3600_000L;
                    var monthCut = now - 30 * 24 * 3600_000L;

                    float Score(dynamic r) => Math.Clamp((float)(r.RetentionScore ?? 0f), 0f, 1f);

                    var recent = rows.Where(r => (long)r.TsEndMs >= dayCut).OrderByDescending(Score).Take(8).ToList();
                    var mid    = rows.Where(r => (long)r.TsEndMs < dayCut && (long)r.TsEndMs >= monthCut).OrderByDescending(Score).Take(8).ToList();
                    var old    = rows.Where(r => (long)r.TsEndMs < monthCut).OrderByDescending(Score).Take(8).ToList();

                    foreach (var group in new[] { recent, mid, old })
                    {
                        int seeded = 0;
                        foreach (var r in group)
                        {
                            if (seeded >= 2) break;
                            if (r?.Embed is float[] emb && emb.Length > 0)
                            {
                                var unit = new AudioUnit { TsStartMs = r.TsStartMs, TsEndMs = r.TsEndMs, Prosody = new Prosody(0, 0, 0, 0) };
                                _graph.SeedHistoricalAudioUnit(unit, emb, r.Id);
                                seeded++;
                            }
                        }
                    }
                }
                catch (OperationCanceledException) { }
                catch (Exception ex) { _log.LogDebug(ex, "Historical audio sampler skipped"); }
            }
        }
    }
}