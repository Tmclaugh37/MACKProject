
using System.Diagnostics;

namespace MACKDEV
{
    public record AudioSlice(int SampleRate, short[] Pcm16, long OffsetMs, int DurationMs);
    public record VideoFrame(byte[] Jpeg, int Width, int Height, long OffsetMs);

    public record PublishedAudio(long AnchorMs, AudioSlice Audio);
    public record PublishedVideo(long AnchorMs, VideoFrame Video);

    public record AvPair(
        int AnchorMs,             // perception timeline anchor
        AudioSlice? Audio,        // may be null if truly no audio
        VideoFrame? Video         // may be null if video genuinely absent
    );

    public sealed class AvMuxer : IDisposable
    {
        private readonly ILogger<AvMuxer> _log;
  

        private readonly object _lock = new();

        // Staging (ingest) – always kept sorted by OffsetMs
        private readonly List<AudioSlice> _audioStaging = new();
        private readonly List<VideoFrame> _videoStaging = new();

        private readonly List<AudioSlice> _sceneStaging = new();

        // Published rolling caches (what your AI consumes)
        private readonly LinkedList<PublishedAudio> _audioOut = new();
        private readonly LinkedList<PublishedVideo> _videoOut = new();

        // Publish cadence
        private readonly PeriodicTimer _timer;
        private readonly CancellationTokenSource _cts = new();

        public event Action<AudioSlice>? OnSceneAudioFrame;
        // pacing for video publishes (minimum spacing between published frames)
        public TimeSpan VideoMinInterval { get; set; } = TimeSpan.FromMilliseconds(250);

        // Tunables (still int)
        public const int WindowMs = 15_000;
        public const int TickMs = 20;
        public const int MaxAvSkewMs = 120;
        public const int HoldForVideoMs = 200;
        public const int VideoFreshMs = 700;

        // Time state
        private long _serverBaseTicks;
        private long _clientBaseOffsetMs;
        private bool _clockStarted;

        // Publish state (now long)
        private long _nextAnchorMs = long.MinValue;
        private long _lastVideoArrivalTicks;
        private long _lastAudioPubStart = long.MinValue; 
        private long _lastVideoPubAnchorMs = long.MinValue;



        public AvMuxer()
        {
            _timer = new PeriodicTimer(TimeSpan.FromMilliseconds(TickMs));
            _ = Task.Run(PublishLoop);
        }

        public void Dispose()
        {
            _cts.Cancel();
            _timer.Dispose();
        }

        // Map server monotonic time -> client offset timeline.
        private long ClientNowMs()
        {
            if (!_clockStarted) return 0L;
            var elapsedTicks = Stopwatch.GetTimestamp() - _serverBaseTicks;
            var elapsedMs = elapsedTicks * 1000L / Stopwatch.Frequency;
            return _clientBaseOffsetMs + elapsedMs;
        }

        public (long now, long latestMedia, long nextAnchor, int aOut, int vOut) GetStats()
        {
            lock (_lock)
            {
                return (ClientNowMs(),
                        LatestMediaMsUnsafe(),
                        _nextAnchorMs,
                        _audioOut.Count,
                        _videoOut.Count);
            }
        }

        private bool VideoFresh()
        {
            var sinceLastVideoMs = (int)((Stopwatch.GetTimestamp() - _lastVideoArrivalTicks) * 1000L / Stopwatch.Frequency);
            return sinceLastVideoMs <= VideoFreshMs;
        }

        // --- Public API (split ingest) ------------------------------------------

        // AUDIO-ONLY ingest
        public void IngestAudio(long t0Ms, IEnumerable<AudioSlice> audios)
        {
            lock (_lock)
            {
                EnsureClockInitialized(t0Ms);
                foreach (var a in audios)
                {
                    var abs = new AudioSlice(a.SampleRate, a.Pcm16, checked(t0Ms + a.OffsetMs), a.DurationMs);
                    SortedInsertAudio(_audioStaging, abs);
                }
                TrimWindow(_audioStaging, x => x.OffsetMs + x.DurationMs);
            }
        }
        public void IngestVideo(long t0Ms, VideoFrame video)
        {
            lock (_lock)
            {
                EnsureClockInitialized(t0Ms);
                var abs = new VideoFrame(video.Jpeg, video.Width, video.Height, checked(t0Ms + video.OffsetMs));
                SortedInsertVideo(_videoStaging, abs);
                _lastVideoArrivalTicks = Stopwatch.GetTimestamp();
                TrimWindow(_videoStaging, x => x.OffsetMs);
            }
        }
        // Scene-bus ingest (un-gated): push *all* sources here
        public void IngestAudioScene(long t0Ms, IEnumerable<AudioSlice> audios)
        {
            lock (_lock)
            {
                EnsureClockInitialized(t0Ms);
                foreach (var a in audios)
                {
                    // VAD gate before staging; skips near-silence or pure noise
                    if (!MACKDEV.AI.AudioDSP.HasVoice(a.Pcm16)) continue;

                    var abs = new AudioSlice(a.SampleRate, a.Pcm16, checked(t0Ms + a.OffsetMs), a.DurationMs);
                    SortedInsertAudio(_sceneStaging, abs);
                }
                TrimWindow(_sceneStaging, x => x.OffsetMs + x.DurationMs);
            }
        }


        // --- Core loop -----------------------------------------------------------

        private async Task PublishLoop()
        {
            try
            {
                while (await _timer.WaitForNextTickAsync(_cts.Token))
                {
                    Tick();
                }
            }
            catch (OperationCanceledException) { }
        }
        private long LatestMediaMsUnsafe()
        {
            long lastA = _audioStaging.Count > 0 ? _audioStaging[^1].OffsetMs + _audioStaging[^1].DurationMs : long.MinValue;
            long lastV = _videoStaging.Count > 0 ? _videoStaging[^1].OffsetMs : long.MinValue;
            return Math.Max(lastA, lastV);
        }

        private void Tick()
        {
            List<AudioSlice>? fire = null;   // <-- collect outside the lock

            lock (_lock)
            {
                if (!_clockStarted) return;
                SnapToMediaIfFuture();

                var nowClient = ClientNowMs();
                var horizonClock = nowClient - HoldForVideoMs;
                var latestMedia = LatestMediaMsUnsafe();
                var horizon = latestMedia != long.MinValue ? Math.Min(horizonClock, latestMedia) : horizonClock;

                if (_nextAnchorMs == long.MinValue)
                    _nextAnchorMs = Math.Max(0, horizon - WindowMs);

                while (_nextAnchorMs <= horizon)
                {
                    var anchor = _nextAnchorMs;
                    var gatedCovering = FindAllCovering(_audioStaging, anchor);
                    var a = MixSlices(gatedCovering);
                    var v = FindNearestVideo(_videoStaging, anchor, MaxAvSkewMs);
                    var expectVideo = VideoFresh();

                    if (expectVideo && v is null && a is null)
                    {
                        var tooLate = (nowClient - anchor) > (HoldForVideoMs + 200);
                        if (!tooLate) { _nextAnchorMs += TickMs; continue; }
                    }

                    // SCENE from scene staging (not the gated per-source staging)
                    var coveringScene = FindAllCovering(_sceneStaging, anchor);
                    var scene = MixSlices(coveringScene);
                    if (scene is not null) (fire ??= new List<AudioSlice>()).Add(scene);  // <-- collect, don't fire

                    Publish(anchor, a, v);
                    _nextAnchorMs += TickMs;
                }

                var cutoffAnchor = nowClient - WindowMs;
                TrimOutputWindow(_audioOut, pa => pa.AnchorMs, cutoffAnchor);
                TrimOutputWindow(_videoOut, pv => pv.AnchorMs, cutoffAnchor);
            }

            // Fire outside the lock
            if (fire is not null)
                for (int i = 0; i < fire.Count; i++)
                    OnSceneAudioFrame?.Invoke(fire[i]);
        }



        private void Publish(long anchor, AudioSlice? a, VideoFrame? v)
        {
            if (a is not null && a.OffsetMs != _lastAudioPubStart)
            {
                _audioOut.AddLast(new PublishedAudio(anchor, a));
                _lastAudioPubStart = a.OffsetMs;
            }
           if (v is not null)
            {
                var minGap = (long)VideoMinInterval.TotalMilliseconds;
                if (_lastVideoPubAnchorMs == long.MinValue || (anchor - _lastVideoPubAnchorMs) >= minGap)
                {
                    _videoOut.AddLast(new PublishedVideo(anchor, v));
                    _lastVideoPubAnchorMs = anchor;
                }
            }
        }

        // --- Helpers: staging searches & inserts --------------------------------

        public PublishedAudio? NextAudioAfter(long minAnchorMs)
        {
            lock (_lock)
            {
                foreach (var pa in _audioOut)
                    if (pa.AnchorMs > minAnchorMs) return pa;
                return null;
            }
        }

        public PublishedVideo? NextVideoAfter(long minAnchorMs)
        {
            lock (_lock)
            {
                foreach (var pv in _videoOut)
                    if (pv.AnchorMs > minAnchorMs) return pv;
                return null;
            }
        }

        private static void SortedInsertAudio(List<AudioSlice> list, AudioSlice a)
        {
            // binary insert by OffsetMs
            int lo = 0, hi = list.Count - 1;
            while (lo <= hi)
            {
                int mid = (lo + hi) >> 1;
                if (list[mid].OffsetMs <= a.OffsetMs) lo = mid + 1;
                else hi = mid - 1;
            }
            list.Insert(lo, a);
        }

        private static void SortedInsertVideo(List<VideoFrame> list, VideoFrame v)
        {
            int lo = 0, hi = list.Count - 1;
            while (lo <= hi)
            {
                int mid = (lo + hi) >> 1;
                if (list[mid].OffsetMs <= v.OffsetMs) lo = mid + 1;
                else hi = mid - 1;
            }
            list.Insert(lo, v);
        }
        private static AudioSlice? FindAudioCovering(IEnumerable<AudioSlice> list, long tMs)
        {
            foreach (var a in list)
            {
                var start = a.OffsetMs;
                var end = start + a.DurationMs; // 20ms
                if (tMs >= start && tMs < end) return a;  // no ±fudge
                if (start > tMs) break;
            }
            return null;
        }
        /* private static AudioSlice? FindAudioCovering(IEnumerable<AudioSlice> list, int tMs)
         {
             foreach (var a in list)
             {
                 var start = a.OffsetMs;
                 var end = a.OffsetMs + a.DurationMs;
                 if (tMs >= start && tMs < end) return a;lic PublishedAudio? NextAudioAf
                 if (start > tMs) break;
             }
             return null;
         }*/

        private static VideoFrame? FindNearestVideo(IEnumerable<VideoFrame> list, long anchorMs, int maxDelta)
        {
            VideoFrame? best = null; var bestDelta = long.MaxValue;
            foreach (var v in list)
            {
                var d = Math.Abs(v.OffsetMs - anchorMs);
                if (d < bestDelta) { bestDelta = d; best = v; if (d == 0) break; }
                if (v.OffsetMs > anchorMs && d > bestDelta) break;
            }
            return bestDelta <= maxDelta ? best : null;
        }
        private void TrimWindow<T>(List<T> list, Func<T, long> endMsSelector)
        {
            var cutoff = ClientNowMs() - WindowMs;
            int keepFrom = 0;
            while (keepFrom < list.Count && endMsSelector(list[keepFrom]) < cutoff) keepFrom++;
            if (keepFrom > 0) list.RemoveRange(0, keepFrom);
        }

        private static void TrimOutputWindow<T>(LinkedList<T> list, Func<T, long> anchorSelector, long cutoffAnchor)
        {
            while (list.First is not null && anchorSelector(list.First.Value) < cutoffAnchor)
                list.RemoveFirst();
        }

        private void EnsureClockInitialized(long t0Ms)
        {
            if (_clockStarted) return;
            _serverBaseTicks = Stopwatch.GetTimestamp();
            _clientBaseOffsetMs = t0Ms;
            _clockStarted = true;

            _nextAnchorMs = ClientNowMs() - HoldForVideoMs;
            if (_nextAnchorMs < 0) _nextAnchorMs = 0;

            SnapToMediaIfFuture(t0Ms);
        }

        // Utility: little-endian byte[] → short[]
        public static short[] BytesToInt16(byte[] pcmLittleEndian)
        {
            if (pcmLittleEndian == null || pcmLittleEndian.Length == 0) return Array.Empty<short>();
            var shorts = new short[pcmLittleEndian.Length / 2];
            Buffer.BlockCopy(pcmLittleEndian, 0, shorts, 0, shorts.Length * 2);
            return shorts;
        }

        public void Reset()
        {
            lock (_lock)
            {
                _audioStaging.Clear();
                _videoStaging.Clear();
                _sceneStaging.Clear();   // <-- add this
                _audioOut.Clear();
                _videoOut.Clear();
                _clockStarted = false;
                _nextAnchorMs = long.MinValue;
                _lastAudioPubStart = long.MinValue;
                _lastVideoArrivalTicks = 0; _lastVideoPubAnchorMs = long.MinValue;
            }
        }

        private void SnapToMediaIfFuture(long maxLeadMs = 500, long slackMs = HoldForVideoMs)
        {
            var now = ClientNowMs();
            var latest = LatestMediaMsUnsafe();
            if (latest == long.MinValue) return;

            var lead = latest - now;
            if (lead > maxLeadMs)
            {
                // Pull the client clock forward so "now" is just behind the latest media
                _clientBaseOffsetMs += (lead - slackMs);
                _nextAnchorMs = ClientNowMs() - slackMs;
            }
        }

        private static List<AudioSlice> FindAllCovering(List<AudioSlice> list, long tMs)
        {
            var res = new List<AudioSlice>();
            foreach (var a in list)
            {
                long start = a.OffsetMs, end = start + a.DurationMs;
                if (tMs >= start && tMs < end) res.Add(a);
                if (start > tMs) break;
            }
            return res;
        }

        private static AudioSlice? MixSlices(IReadOnlyList<AudioSlice> slices)
        {
            if (slices == null || slices.Count == 0) return null;
            int n = slices[0].Pcm16.Length, sr = slices[0].SampleRate, dur = slices[0].DurationMs;
            var acc = new float[n]; int used = 0;
            foreach (var s in slices)
            {
                if (s.SampleRate != sr || s.DurationMs != dur || s.Pcm16.Length != n) continue;
                for (int i = 0; i < n; i++) acc[i] += s.Pcm16[i] / 32768f;
                used++;
            }
            if (used == 0) return null;
            float peak = 1e-6f;
            for (int i = 0; i < n; i++) peak = MathF.Max(peak, MathF.Abs(acc[i]));
            float norm = peak > 1f ? 1f / peak : 1f;
            var mixed = new short[n];
            for (int i = 0; i < n; i++) mixed[i] = (short)MathF.Round(MathF.Max(-1f, MathF.Min(1f, acc[i] * norm)) * 32767f);
            long off = slices.Min(s => s.OffsetMs);
            return new AudioSlice(sr, mixed, off, dur);
        }

    }

    // NOTE: AvPacket/inner DTOs are assumed to be defined elsewhere in your codebase.
    // Signatures above match the example you provided:
    // - packet.T0Ms (long/int)
    // - packet.Audio: collection with Pcm16 (byte[] LE), SampleRate (int), OffsetMs (long/int), DurationMs (int)
    // - packet.Video: object with Jpeg (byte[]), Width/Height (int), OffsetMs (long/int)
}
