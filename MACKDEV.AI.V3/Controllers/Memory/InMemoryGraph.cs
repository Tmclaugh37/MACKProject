

using MACKDEV.AI.Persistence;
using MACKDEV.AI;
using MACKDEV.Controllers;

namespace MACKDEV.AI
{
    using GraphAwareRetrieval;
    using System.Diagnostics;
    using System.Drawing;
    using System.Text.Json;
    public partial class InMemoryGraph
    {
        private readonly object _audioBucketLock = new();
         // ===== Prosody memory (for mimicry) =====
        private Prosody _lastHeardProsody;
        private long _lastHeardAtMs;

   
        public bool TryGetRecentHeardProsody(out Prosody p)
        {
            long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            if (now - _lastHeardAtMs< 5000) { p = _lastHeardProsody; return true; }
p = default;
            return false;
        }
      
        private Prosody _lastHeard;
        private long _lastHeardAt;
 
        public void NoteHeardProsody(Prosody p)
        {
            _lastHeard = p;
            _lastHeardAt = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            _lastHeardProsody = p;
            _lastHeardAtMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        }
        public void ResetAudioBucketChain()
        {
            lock (_audioBucketLock) // same lock used in the bigram update
            {
                _lastBucket = -1;
                _lastUnitEndMs = 0;
            }
        }
        public void ResetAudioBucketStats()
        {
            lock (_audioBucketLock)
            {
                _bucketCounts.Clear();
                _lastBucket = -1;
                _lastUnitEndMs = 0;
            }
        }
        private int _sameBucketRun = 0;  // how many consecutive units hit the same bucket
        private const float HabituationPenaltyBase = 0.04f;  // starting attenuation
        private const float HabituationPenaltyStep = 0.02f;  // grows with run length (logarithmically below)
        private const float HabituationPenaltyCap = 0.15f;  // never exceed this
        private const int AudioUnitCap = 12000; // ~3–5 minutes of units; tune to taste
        private const int ImagePatchCap = 4096;
        private readonly object _roiEmbLock = new();
        private float[]? _lastRoiEmb;  // raw image embedding
        private long _lastRoiEmbMs;
        private readonly IBatchingEdgeStore? _edges;
        private readonly Dictionary<(string from, string to, string type), (float trace, int count, long lastMs)> _eligEdges = new();
        private string? _lastPersistedAudioId; // keep between units
        public event Action? SnapshotHint;
        private readonly Dictionary<long, int> _bucketCounts = new();
        private int _lastBucket = -1;
        private long _lastUnitEndMs = 0;
        private readonly object _roiRectLock = new();
        private Rectangle _lastRoiRect;
        private int _lastFrameW, _lastFrameH;
        private readonly Queue<(long ts, float cx)> _roiCenters = new(); // last few centers (x)
        private readonly LinkedList<(long ts, string key)> _recentAffords = new();
        private readonly object _recentAffordsLock = new();
        private const int AffordKeepMs = 4000;
        private readonly AssocBuffer _assoc = new AssocBuffer(300);
        public int AudioUnitCount { get { _poolLock.EnterReadLock(); try { return _audioUnits.Count; } finally { _poolLock.ExitReadLock(); } } }
        private float _noveltyEma = 1f; // 0=new‑like, 1=very novel in your Novelty()
        private float _boredom = 0f; // 0..1
        private long _lastDriveUpdateMs = 0;
        private readonly object _roiLock = new();
        private float[]? _lastRoiJoint;   // normalized, joint-space
        private long _lastRoiMs;
        private const int ROI_DECAY_MS = 3000;
        private const int JointCap = 5000;
        public float Boredom => _boredom;
        public float NoveltyEma => _noveltyEma;
        private int _lastReclusterSeenUnits = 0;


        public InMemoryGraph(IBatchingEdgeStore? edges = null)
        {
            _edges = edges;
        }
        // Minimal feature store (if you already have one, adapt these bodies to call into it)
        private readonly Dictionary<string, GraphFeatures> _featuresById = new(StringComparer.OrdinalIgnoreCase);

        // If you track edges in memory, keep a light adjacency
        private readonly Dictionary<(string src, string dst), EdgeRec> _adj = new();
        private sealed class EdgeRec
        {
            public string Src = "";
            public string Dst = "";
            public float Weight;
            public DateTimeOffset LastTouched;
        }
        // Add/refresh features for a node (no heavy recompute here)
        public void UpsertFeatures(string id, GraphFeatures f)
        {
            _featuresById[id] = f;
        }

        // Add/update a directional edge with a weight
        public void UpsertEdge(string srcId, string dstId, float weight, DateTimeOffset? when = null)
        {
            var key = (srcId, dstId);
            if (_adj.TryGetValue(key, out var rec))
            {
                rec.Weight = weight;
                rec.LastTouched = when ?? DateTimeOffset.UtcNow;
            }
            else
            {
                _adj[key] = new EdgeRec
                {
                    Src = srcId,
                    Dst = dstId,
                    Weight = weight,
                    LastTouched = when ?? DateTimeOffset.UtcNow
                };
            }
        }


        // Bulk-refresh feature values from the DB provider
        public void RefreshFeatures(IReadOnlyDictionary<string, GraphFeatures> updates)
        {
            foreach (var kvp in updates)
                _featuresById[kvp.Key] = kvp.Value;
        }

        // Return hottest IDs in memory for the sweeper (by recency/uses)
        public IReadOnlyList<(string Id, GraphFeatures Features)> TopHot(int count)
        {
            // Heuristic: order by MemoryRecency desc, then Uses desc, then RetentionScore desc
            return _featuresById
                .OrderByDescending(kvp => kvp.Value.MemoryRecency)
                .ThenByDescending(kvp => kvp.Value.Uses)
                .ThenByDescending(kvp => kvp.Value.RetentionScore)
                .Take(count)
                .Select(kvp => (kvp.Key, kvp.Value))
                .ToList();
        }
        public long GetAudioEndMs(string id)
        {
            // search live pool
            for (int i = _audioUnits.Count - 1; i >= 0; i--)
                if (_audioUnits[i].id == id) return _audioUnits[i].unit.TsEndMs;
            // search historical
            for (int i = _histAudio.Count - 1; i >= 0; i--)
                if (_histAudio[i].id == id) return _histAudio[i].unit.TsEndMs;
            return 0;
        }
        private HashSet<string> _flashFav = new(StringComparer.OrdinalIgnoreCase);
        public void SetFlashFavorites(IEnumerable<string> ids)
        {
            _flashFav = ids != null ? new HashSet<string>(ids, StringComparer.OrdinalIgnoreCase)
                                    : new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        }
                // --- Concept centroid store (EMA by modality) ---
        private sealed class ConceptState
        {
            public long LastMs;
            public float[]? AudioC;  public int AudioN;
            public float[]? VisionC; public int VisionN;
            public float[]? JointC;  public int JointN;
        }
        private readonly Dictionary<string, ConceptState> _concepts = new(StringComparer.OrdinalIgnoreCase);

        private static void Ema(ref float[]? c, float[] v, float alpha)
        {
            if (v == null) return;
            if (c == null || c.Length != v.Length) { c = (float[])v.Clone(); return; }
            for (int i = 0; i < v.Length; i++) c[i] = c[i] + alpha * (v[i] - c[i]);
        }

        public void UpdateConceptCentroid(string conceptId, Modality modality, float[] emb, long nowMs, float alpha = 0.15f)
        {
            if (string.IsNullOrWhiteSpace(conceptId) || emb == null) return;
            if (!conceptId.StartsWith("concept:", StringComparison.OrdinalIgnoreCase)) return;
            if (!_concepts.TryGetValue(conceptId, out var c)) _concepts[conceptId] = c = new ConceptState();
            c.LastMs = nowMs;
            switch (modality)
            {
                case Modality.Audio:  Ema(ref c.AudioC,  emb, alpha);  c.AudioN++;  break;
                case Modality.Image:  Ema(ref c.VisionC, emb, alpha);  c.VisionN++; break;
                default:
                    // joint or text-backed: treat as joint if sized accordingly
                    Ema(ref c.JointC, emb, alpha); c.JointN++; break;
            }
        }
        public bool TryGetConceptCentroid(string conceptId, Modality modality, out float[] centroid)
        {
            centroid = Array.Empty<float>();
            if (!_concepts.TryGetValue(conceptId, out var c)) return false;
            switch (modality)
            {
                case Modality.Audio:  if (c.AudioC != null) { centroid = c.AudioC;  return true; } break;
                case Modality.Image:  if (c.VisionC != null){ centroid = c.VisionC; return true; } break;
                default:              if (c.JointC != null) { centroid = c.JointC;  return true; } break;
            }
            return false;
        }
        public bool HasFlashFavorite(string id) => !string.IsNullOrEmpty(id) && _flashFav.Contains(id);
        public List<(long ts, float[] v)> ExportJointRing(int keep = 60)
        {
            var js = SnapshotJointsSince(Now() - 60000, 512);
            return js.TakeLast(Math.Max(1, keep)).Select(p => (p.ts, p.j)).ToList();
        }
        public void ImportJointRing(IEnumerable<(long ts, float[] v)> data)
        {
            foreach (var (ts, v) in data ?? Array.Empty<(long, float[])>())
                ObserveJoint(v, ts);
        }
        public List<(string id, float act)> TakeActivationSnapshot(int k, long nowMs)
        {
            // decayed values, real magnitude
            var items = _activation.Select(kv =>
            {
                var decayed = (float)(kv.Value.act * Math.Pow(0.5, (nowMs - kv.Value.ts) / ActDecayHalfLifeMs));
                return (kv.Key, decayed);
            })
            .Where(x => x.Item2 > 0f)
            .OrderByDescending(x => x.Item2)
            .Take(k)
            .ToList();

            return items;
        }
        public void RestoreActivation(IEnumerable<(string id, float act)> items, long nowMs, float boost = 0.25f)
        {
            foreach (var (id, act) in items ?? Array.Empty<(string, float)>())
                BoostActivation(id, boost * (0.5f + 0.5f * act), nowMs);
        }
        public void SetDrives(float noveltyEma, float boredom)
        {
            _noveltyEma = noveltyEma; _boredom = boredom;
        }
        static long Now() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        // call this when you compute a fresh ROI embedding
        public void SetRoiEmbedding(float[] emb, long ts)
        {
            if (emb is null || emb.Length == 0) return;
            lock (_roiEmbLock)
            {
                _lastRoiEmb = emb.ToArray();
                _lastRoiEmbMs = ts;
            }
        }
        // Lightweight LP proxy: learning-progress is high when recent surprise decreases while novelty remains.
        private readonly Queue<(long ts, float surprise, float novelty)> _lpWin = new();
        public float LearningProgress01 { get; private set; } = 0.5f;
        public void NoteSurpriseNovelty(long tsMs, float surprise01, float novelty01)
        {
            _lpWin.Enqueue((tsMs, surprise01, novelty01));
            while (_lpWin.Count > 120 && _lpWin.Peek().ts < tsMs - 60000) _lpWin.Dequeue();
            if (_lpWin.Count > 8)
            {
                var arr = _lpWin.ToArray();
                // LP ≈ decreasing surprise + sustained novelty
                float dS = arr[^1].surprise - arr[Math.Max(0, arr.Length - 8)].surprise;
                float n = arr.Select(x => x.novelty).Average();
                var lp = Math.Clamp(0.5f + 0.7f * (-dS) + 0.3f * n, 0f, 1f);
                LearningProgress01 = lp;
            }
        }
        public async Task ReinforceEdgeAsync(string fromId, string toId, string type, float signal, long nowMs)
        {
            // signal ∈ [0..1] for “how strongly did this cofire”
            var key = (fromId, toId, type);

            // decay old trace
            float decay = 0.005f; // very slow decay per call
            float lr = 0.25f;  // learning rate for this pulse

            if (_eligEdges.TryGetValue(key, out var v))
            {
                // burst smoothing: every 3rd reinforcement in a short window gets a slightly higher LR
                var bump = ((v.count + 1) % 3 == 0) ? 0.10f : 0f;
                var trace = MathF.Max(0f, v.trace * (1f - decay)) + (lr + bump) * signal;
                var count = v.count + 1;
                _eligEdges[key] = (trace, count, nowMs);

                // Weight scales with trace, clamp to sane small range
                float w = MathF.Min(0.95f, 0.55f + 0.35f * trace);
                _ = _edges?.UpsertEdgeAsync(fromId, toId, type, w, nowMs, count);
            }
            else
            {
                var trace = lr * signal;
                _eligEdges[key] = (trace, 1, nowMs);
                float w = MathF.Min(0.8f, 0.55f + 0.35f * trace);
                _ = _edges?.UpsertEdgeAsync(fromId, toId, type, w, nowMs, 1);
            }
        }

        // (re-ranker removed; requires schema not present in this build)
        // prefer the live ROI emb; fall back to historical seed if none yet
        public bool TryGetLatestRoi(out float[] embedding, out long tsMs)
        {
            lock (_roiEmbLock)
            {
                if (_lastRoiEmb != null)
                {
                    embedding = _lastRoiEmb;
                    tsMs = _lastRoiEmbMs;
                    return true;
                }
            }
            if (_histImages.Count > 0)
            {
                var (emb, patch) = _histImages[^1];
                embedding = emb; tsMs = patch.TsMs;
                return true;
            }
            embedding = Array.Empty<float>(); tsMs = 0; return false;
        }
        private readonly List<(float[] joint, long ts)> _joint = new();
        public void ObserveJoint(float[] v, long ts)
        {
            _joint.Add((v, ts));
            if (_joint.Count > JointCap)
                _joint.RemoveRange(0, _joint.Count - JointCap);

            // Downsample to ~2Hz snapshots for ring
            if (ts - _lastJointSnapMs >= 500)
            {
                _lastJointSnapMs = ts;
                var copy = new float[v.Length];
                Array.Copy(v, copy, v.Length);
                _jointRing.Enqueue((copy, ts));
                while (_jointRing.Count > JointRingCap) _jointRing.Dequeue();

                var n = JointNovelty(copy);
                UpdateDrives(0.5f * n, ts);
            }
        }
        private static int BucketOf(float[] emb)
        {
            // 8-bit simhash over first 8 dims: fast & coarse
            int b = 0;
            for (int i = 0; i < Math.Min(8, emb.Length); i++)
                if (emb[i] >= 0) b |= (1 << i);
            return b; // 0..255
        }

        public void ObserveAffordanceTag(long ts, string tag)
        {
            if (string.IsNullOrWhiteSpace(tag)) return;
            var key = $"t:{tag}";
            _assoc.Observe(ts, key);

            // NEW: keep a rolling window of recent affordance keys
            lock (_recentAffordsLock)
            {
                _recentAffords.AddLast((ts, key));
                var cutoff = ts - AffordKeepMs;
                while (_recentAffords.First is { } n && n.Value.ts < cutoff)
                    _recentAffords.RemoveFirst();
            }
        }
        public HashSet<string> GetRecentAffordanceKeys(long nowMs, int windowMs = 1500)
        {
            var cut = nowMs - Math.Max(200, windowMs);
            var res = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            lock (_recentAffordsLock)
            {
                foreach (var (ts, key) in _recentAffords)
                    if (ts >= cut) res.Add(key);
            }
            return res;
        }
        private readonly Dictionary<string, (double yieldRate, int seen, int yielded)> _overlap = new();
        private int _minSilenceMs = 600; // adaptive
        private readonly List<(string? id, float[] emb, AudioUnit unit)> _audioUnits = new();
        private readonly List<(float[] emb, VisionPatch patch)> _imagePatches = new();
        private long _lastReclusterMs = 0;
        private long _lastSpeakMs = 0;
        private long _lastThinkMs = 0;
        private long _curiosityUntilMs = 0;
        private float _curiositySilenceScale = 1f;
        private long _lastPersistedEndMs = 0;

        private readonly Random _rng = new(1234);

        // --- Joint snapshot ring for novelty smoothing ---
        private readonly Queue<(float[] j, long ts)> _jointRing = new();
        private const int JointRingCap = 120; // ~2 Hz * 60 s
        private long _lastJointSnapMs = 0;

        // Simple centroids
        private readonly List<float[]> _audioCentroids = new();
        private readonly List<float[]> _imageCentroids = new();
        private readonly Dictionary<string, (float[] c, int n)> _src = new();

        private static string HashKey(float[] e)
        {
            // lightweight 64‑bit hash bucket so keys are stable across runs
            ulong h = 1469598103934665603UL; foreach (var v in e) { var u = BitConverter.SingleToInt32Bits(v); h ^= (ulong)u; h *= 1099511628211UL; }
            return (h % 65536).ToString("x4");
        }

        public void SetRoiRect(Rectangle r, int frameW, int frameH, long nowMs)
        {
            lock (_roiRectLock)
            {
                _lastRoiRect = r; _lastFrameW = frameW; _lastFrameH = frameH;
                float cx = r.Width > 0 ? (r.Left + r.Width * 0.5f) : 0f;
                _roiCenters.Enqueue((nowMs, cx));
                while (_roiCenters.Count > 24) _roiCenters.Dequeue(); // ~last few seconds
            }
        }

        public bool TryGetLatestAudioId(out string? id)
        {
            _poolLock.EnterReadLock();
            try
            {
                for (int i = _audioUnits.Count - 1; i >= 0; i--)
                {
                    var t = _audioUnits[i];
                    if (!string.IsNullOrEmpty(t.id)) { id = t.id; return true; }
                }
                id = null; return false;
            }
            finally { _poolLock.ExitReadLock(); }
        }

        public IEnumerable<string> RecentAudioIds(long sinceMs, int max = 512)
        {
            _poolLock.EnterReadLock();
            try
            {
                int emitted = 0;
                for (int i = _audioUnits.Count - 1; i >= 0 && emitted < max; i--)
                {
                    var t = _audioUnits[i];
                    if (t.unit.TsEndMs < sinceMs) break;
                    if (!string.IsNullOrEmpty(t.id)) { emitted++; yield return t.id!; }
                }
            }
            finally { _poolLock.ExitReadLock(); }
        }

        public static class EpisodeIdProvider
        {
            private static volatile string? _current;
            public static void Set(string id) => _current = id;
            public static bool TryGet(out string? id) { id = _current; return !string.IsNullOrEmpty(id); }
        }
        public sealed class WorkingGraphSnapshotV1
        {
            public long LastThinkMs { get; set; }
            public long LastSpeakMs { get; set; }
            public long LastReclusterMs { get; set; }

            public List<AudioSnap> Audio { get; set; } = new();
            public List<ImageSnap> Images { get; set; } = new();
        }

        public sealed class AudioSnap
        {
            public float[] Emb { get; set; } = Array.Empty<float>();
            public long T0 { get; set; }
            public long T1 { get; set; }
            public Prosody Pros { get; set; } = new Prosody(0, 0, 0, 0);
        }

        public sealed class ImageSnap
        {
            public float[] Emb { get; set; } = Array.Empty<float>();
            public long Ts { get; set; }
            public int W { get; set; }
            public int H { get; set; }
        }

        public byte[] ExportSnapshotV1()
        {
            var s = new WorkingGraphSnapshotV1
            {
                LastThinkMs = _lastThinkMs,
                LastSpeakMs = _lastSpeakMs,
                LastReclusterMs = _lastReclusterMs,
                Audio = _audioUnits
                    .TakeLast(1024)
                    .Where(t => t.emb != null && t.emb.Length > 0)
                    .Select(t => new AudioSnap
                    {
                        Emb = t.emb,
                        T0 = t.unit.TsStartMs,
                        T1 = t.unit.TsEndMs,
                        Pros = t.unit.Prosody
                    }).ToList(),
                Images = _imagePatches
                    .TakeLast(512)
                    .Where(t => t.emb != null && t.emb.Length > 0)
                    .Select(t => new ImageSnap
                    {
                        Emb = t.emb,
                        Ts = t.patch.TsMs,
                        W = t.patch.Width,
                        H = t.patch.Height
                    }).ToList(),
            };
            return System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(s);
        }

        public void ImportSnapshotV1(byte[] snap)
        {
            var s = System.Text.Json.JsonSerializer.Deserialize<WorkingGraphSnapshotV1>(snap);
            if (s == null) return;

            _audioUnits.Clear();
            foreach (var a in s.Audio)
            {
                if (a.Emb != null && a.Emb.Length > 0)
                {
                    var unit = new AudioUnit { TsStartMs = a.T0, TsEndMs = a.T1, Prosody = a.Pros };
                    // seed into WORKING pool without drive/assoc side-effects
                    _audioUnits.Add((id: null, emb: a.Emb, unit));
                }
            }

            _imagePatches.Clear();
            foreach (var i in s.Images)
                _imagePatches.Add((i.Emb, new VisionPatch { TsMs = i.Ts, Width = i.W, Height = i.H }));

            _lastThinkMs = s.LastThinkMs;
            _lastSpeakMs = s.LastSpeakMs;
            _lastReclusterMs = s.LastReclusterMs;
        }










        // Public wrapper to reuse the internal 8-bit bucket logic
        public int BucketOfAudio(float[] emb) => (emb == null || emb.Length == 0) ? -1 : BucketOf(emb);

        // Return a tiny bonus (~0..0.10) for frequent (prevB -> nextB) transitions
        public float TransitionBias(int prevB, int nextB)
        {
            if (prevB < 0 || nextB < 0) return 0f;
            lock (_audioBucketLock)
            {
                long key = ((long)prevB << 32) | (uint)nextB;
                _bucketCounts.TryGetValue(key, out var c);

                int rowSum = 0; long row = ((long)prevB << 32);
                for (int nb = 0; nb < 256; nb++)
                {
                    _bucketCounts.TryGetValue(row | (uint)nb, out var cc);
                    rowSum += cc;
                }
                float p = (c + 1f) / (rowSum + 256f);
                const float uniform = 1f / 256f;
                return MathF.Max(0f, (p - uniform) / (1f - uniform)); // 0..1
            }
        }
        public (bool ok, int dir, float mag01) RoiMotion(long nowMs, int windowMs = 600)
        {
            lock (_roiRectLock)
            {
                if (_roiCenters.Count < 2) return (false, 0, 0f);
                long cut = nowMs - windowMs;
                var pts = _roiCenters.Where(p => p.ts >= cut).ToList();
                if (pts.Count < 2 || _lastFrameW <= 0) return (false, 0, 0f);
                float dx = pts.Last().cx - pts.First().cx;
                float mag = Math.Clamp(Math.Abs(dx) / Math.Max(1f, _lastFrameW * 0.25f), 0f, 1f);
                int dir = dx < 0 ? -1 : (dx > 0 ? +1 : 0);
                return (true, dir, mag);
            }
        }
        public List<string> FreshTagKeys(long nowMs, int withinMs = 900)
        {
            // Only the t:* keys (affordances) that are fresh in the scene window
            var keys = _assoc.RecentKeys(nowMs, withinMs);
            return keys.Where(k => k.StartsWith("t:", StringComparison.Ordinal)).ToList();
        }
        // Surface associations (for dreaming/speaking intent)
        public List<string> UsuallyWithAudio(float[] emb, int k = 5)
        {
            var key = $"a:{HashKey(emb)}";
            return _assoc.TopCoOccurring(key, k).Select(p => p.key).ToList();
        }
        public List<(float[] emb, AudioUnit unit)> SnapshotAudioPool(int take = 1024)
        {
            _poolLock.EnterReadLock();
            try
            {
                var res = new List<(float[] emb, AudioUnit unit)>(Math.Min(take, _audioUnits.Count));
                int start = Math.Max(0, _audioUnits.Count - take);
                for (int i = start; i < _audioUnits.Count; i++)
                {
                    var t = _audioUnits[i];
                    if (t.emb is { Length: > 0 } && t.unit?.Pcm16 is { Length: > 0 })
                        res.Add((t.emb, t.unit));
                }
                return res;
            }
            finally { _poolLock.ExitReadLock(); }
        }

        private readonly ReaderWriterLockSlim _poolLock = new();
        public void ObserveAudioUnit(AudioUnit unit, float[] emb, string? id = null)
        {
            int countAfter;
            // Priority admission (lighten low-value units when pool is large)
            var retentionScore = MemRetention.ScoreAudioUnit(unit.SourceRef ?? "unknown", unit.Prosody, emb, Novelty(emb));
            bool lighten = (_audioUnits.Count > 8000) && (retentionScore < 0.35f);
            
            _poolLock.EnterWriteLock();
            try
            {
                // store unit but optionally strip PCM immediately for low-value units when pool is large
                _audioUnits.Add((id, lighten ? emb : emb, lighten ? unit.CloneWithoutPcm() : unit));
                if (_audioUnits.Count > AudioUnitCap)
                    _audioUnits.RemoveRange(0, _audioUnits.Count - AudioUnitCap);
                countAfter = _audioUnits.Count;
            }
            finally { _poolLock.ExitWriteLock(); }


            if (_lastUnitEndMs > 0)
            {
                var gap = unit.TsStartMs - _lastUnitEndMs;
                if (gap > 1000)
                {
                    // decay by 1 per second of silence beyond 1s (min 0)
                    _sameBucketRun = Math.Max(0, _sameBucketRun - (int)((gap - 1000) / 1000));

                    // additional one-shot decay to eligibility traces if we endured a long silence
                    if (gap > 10_000)
                    {
                        var keys = _eligEdges.Keys.ToList();
                        foreach (var k in keys)
                        {
                            var v = _eligEdges[k];
                            var trace = MathF.Max(0f, v.trace * 0.85f); // shave 15% after long gaps
                            _eligEdges[k] = (trace, v.count, v.lastMs);
                        }
                    }
                }
            }



            // --- HABITUATION: attenuate novelty when we repeat the same coarse audio bucket ---
            int prevB; lock (_audioBucketLock) prevB = _lastBucket;               // read with the same lock
            int currB = BucketOf(emb);
            bool sameBucket = (prevB == currB);

            // Compute penalty using current run length *before* we update it later
            float penalty;
            lock (_audioBucketLock)
            {
                // gentle, bounded growth: base + step * log2(1 + run)
                var grow = HabituationPenaltyBase + HabituationPenaltyStep * MathF.Log2(1f + _sameBucketRun);
                penalty = sameBucket ? MathF.Min(HabituationPenaltyCap, grow) : 0f;
            }

            // Low-value units contribute less novelty pressure
            float noveltyAdj = MathF.Max(0f, Novelty(emb) - penalty) * (lighten ? 0.6f : 1f);
            UpdateDrives(noveltyAdj, unit.TsEndMs);

            _assoc.Observe(unit.TsEndMs, $"a:{HashKey(emb)}");

            // --- NEW: batched graph edges ---
            if (_edges != null && id != null)
            {
                _ = _edges.UpsertNodeAsync(id, "mem", unit.TsEndMs);
                // when deciding whether to create the temporal edge:
                if (!string.IsNullOrEmpty(_lastPersistedAudioId) && (unit.TsStartMs - _lastPersistedEndMs) <= 800)
                {
                    int prevBb; lock (_audioBucketLock) prevBb = _lastBucket;
                    int currBb = BucketOf(emb);

                    var w = 0.6f + 0.2f * TransitionBias(prevBb, currBb);
                    _=  ReinforceEdgeAsync(_lastPersistedAudioId, id, "temporal", signal: w /*or 0.6f baseline*/, nowMs: unit.TsEndMs);
                    //_ = _edges.UpsertEdgeAsync(_lastPersistedAudioId!, id, "temporal", w, unit.TsEndMs, 1);
                }
                _lastPersistedAudioId = id;
                _lastPersistedEndMs = unit.TsEndMs; 
            }
            if (_edges != null && id != null && EpisodeIdProvider.TryGet(out var epId) && !string.IsNullOrEmpty(epId))
            {
                _ = ReinforceEdgeAsync(epId!, id, "episode", 0.30f, unit.TsEndMs);
               // _ = _edges.UpsertEdgeAsync(epId!, id, "episode", 0.30f, unit.TsEndMs, 1);
            }
            // --- [AUDIO BUCKET BIGRAM] update per-unit ---
            lock (_audioBucketLock)
            {
                // Break chain on large gaps
                if (_lastUnitEndMs > 0 && (unit.TsStartMs - _lastUnitEndMs) > 800)
                {
                    _lastBucket = -1;
                    _lastUnitEndMs = 0;
                    _sameBucketRun = 0;                 // << reset habituation run on large gaps

                }

                int b = BucketOf(emb);
                if (_lastBucket >= 0)
                {
                    long key = ((long)_lastBucket << 32) | (uint)b;
                    _bucketCounts.TryGetValue(key, out var c);
                    _bucketCounts[key] = c + 1;
                }

                // --- keep run-length (for habituation) ---
                _sameBucketRun = (_lastBucket == b) ? (_sameBucketRun + 1) : 0;  // << add this
                _lastBucket = b;
                _lastUnitEndMs = unit.TsEndMs;
            }
            // in ObserveAudioUnit, every 256 units:
            if ((countAfter % 256) == 0)
            {
                try { SnapshotHint?.Invoke(); } catch { /* never break ingestion */ }
            }
            _lastUnitEndMs = unit.TsEndMs;

            // Optional: occasionally strip PCM of older audio (keep embed & timings)
            if ((countAfter % 1024) == 0) TrimAudioPcmOlderThan(Now() - 5 * 60_000);


        }

       // public void SeedHistoricalAudioUnit(AudioUnit unit, float[] emb, string? id = null)
       // {
            // Seed only; no drives/assoc
        //    _audioUnits.Add((id, emb, unit));
       // }
        // Lightweight resolver by time span
        public bool TryGetUnitId(long ts0, long ts1, out string? id)
        {
            for (int i = _audioUnits.Count - 1; i >= 0; i--)
            {
                var t = _audioUnits[i];
                if (t.unit.TsStartMs == ts0 && t.unit.TsEndMs == ts1)
                { id = t.id; return !string.IsNullOrEmpty(id); }
            }
            id = null; return false;
        }
        public void ObserveImagePatch(VisionPatch patch, float[] emb)
        {
            _imagePatches.Add((emb, patch));
            if (_imagePatches.Count > ImagePatchCap)
            {
                int drop = _imagePatches.Count - ImagePatchCap;
                _imagePatches.RemoveRange(0, drop);
            }
            UpdateDrives(0.5f * Novelty(emb), patch.TsMs);

            _assoc.Observe(patch.TsMs, $"v:{HashKey(emb)}");
        }
        // Optional: occasionally strip PCM of older audio (keep embed & timings)
        private void TrimAudioPcmOlderThan(long cutoffMs)
        {
            _poolLock.EnterWriteLock();
            try
            {
                for (int i = 0; i < _audioUnits.Count; i++)
                {
                    var t = _audioUnits[i];
                    if (t.unit.TsEndMs < cutoffMs && (t.unit.Pcm16?.Length ?? 0) > 0)
                    {
                        t.unit = t.unit.CloneWithoutPcm();
                        _audioUnits[i] = t;
                    }
                }
            }
            finally { _poolLock.ExitWriteLock(); }
        }
        private void UpdateDrives(float novelty, long nowMs)
        {
            // EMA toward novelty (slower to avoid twitchiness)
            float alpha = 0.05f;
            _noveltyEma = (1 - alpha) * _noveltyEma + alpha * novelty;

            // Boredom target: rise on low novelty, fall otherwise
            float tgt = (novelty < 0.35f) ? 1f : 0f;

            // ⬇️ NEW: when boredom is already very high, keep the target pinned high
            if (_boredom > 0.85f) tgt = 1f;

            float beta = 0.02f;
            _boredom = Math.Clamp(_boredom + beta * (tgt - _boredom), 0f, 1f);

            // ⬇️ NEW: quick relief if we suddenly see strong novelty
            if (novelty > 0.70f) _boredom *= 0.96f;

            _lastDriveUpdateMs = nowMs;
        }
        public void LinkTemporal(long nowMs) { /* placeholder for adjacency updates */ }

        public bool ShouldSpeak(long nowMs)
        {
            // Sooner permission, and allow with a small pool (historical or live)
            int baseSilence = Math.Max(1200, MinSilenceBeforeSpeakMs());
            int bonus = (int)(3000 * (1.0f - _boredom));
                return (nowMs - _lastSpeakMs) >= (baseSilence + bonus) && _audioUnits.Count > 1;
        }
        public List<(long ts, float[] j)> SnapshotJointsSince(long sinceMs, int max = 256)
        {
            // _joint is List<(float[] joint, long ts)> in your graph
            var outv = new List<(long ts, float[] j)>();
            for (int i = _joint.Count - 1; i >= 0 && outv.Count < max; i--)
            {
                var (v, ts) = _joint[i];
                if (ts < sinceMs) break;
                var copy = new float[v.Length];
                Array.Copy(v, copy, v.Length);
                outv.Add((ts, copy));
            }
            outv.Reverse();
            return outv;
        }
        public void MarkSpoke(long nowMs) => _lastSpeakMs = nowMs;


        public bool ShouldDream(long nowMs) => (nowMs - _lastThinkMs) >= 2500 && _audioUnits.Count > 4;

        public double YieldRateFor(string src)
        {
            return _overlap.TryGetValue(src, out var s) ? s.yieldRate : 0.0;
        }
        public string? Think(long nowMs)
        {
            if (nowMs - _lastThinkMs < 1500) return null;
            _lastThinkMs = nowMs;

            // Pull a tiny sense of novelty/recency
            float lastPitch = _audioUnits.Count > 0 ? _audioUnits[^1].unit.Prosody.PitchHz : 0f;
            int lastImgW = _imagePatches.Count > 0 ? _imagePatches[^1].patch.Width : 0;

            // Occasionally "imagine" something when few new inputs are landing
            var imagined = (_audioUnits.Count > 8 && _imagePatches.Count == 0 && _rng.NextDouble() < 0.25)
                ? "imagine: scene shapes, faint voices"
                : null;

            return imagined ?? $"thinking: pitch≈{lastPitch:F0}Hz, lastImgW={lastImgW}";
        }


        public bool ReclusterIfDue(long nowMs, out List<(float[] centroid, string label)> updates)
        {
            updates = new();
            if (nowMs - _lastReclusterMs < 10_000) return false;

            // Thread-safe snapshot of embeddings (don’t copy arrays, just refs)
            List<float[]> snapshot;
            int totalCount;
            _poolLock.EnterReadLock();
            try
            {
                totalCount = _audioUnits.Count;
                if (totalCount < 2) return false;

                // Require some new units since last recluster
                if (totalCount <= _lastReclusterSeenUnits) return false;

                snapshot = _audioUnits
                    .Select(t => t.emb)
                    .Where(e => e != null && e.Length > 0)
                    .ToList();
            }
            finally { if (_poolLock.IsReadLockHeld) _poolLock.ExitReadLock(); }

            if (snapshot.Count < 2) return false;

            // Pick the modal (most common) dimension to avoid oddballs poisoning the batch
            var dim = snapshot.GroupBy(e => e.Length).OrderByDescending(g => g.Count()).First().Key;
            var pts = snapshot.Where(p => p.Length == dim).ToList();
            if (pts.Count < 2) return false;

            // (Optional) cap work: keep a recent-biased subsample to bound cost
            const int MaxPts = 2048;
            if (pts.Count > MaxPts)
                pts = pts.Skip(Math.Max(0, pts.Count - MaxPts)).ToList();

            var centroids = Recluster(pts, 8);
            for (int i = 0; i < centroids.Count; i++)
                updates.Add((centroids[i], $"unit-k={i}"));

            if (updates.Count == 0) return false;

            _audioCentroids.Clear();
            _audioCentroids.AddRange(centroids);

            // Commit only after success
            _lastReclusterMs = nowMs;
            _lastReclusterSeenUnits = totalCount;
            return true;
        }


        private List<float[]> Recluster(List<float[]> points, int kmax)
        {
            var res = new List<float[]>();
            if (points.Count == 0) return res;

            int k = Math.Min(kmax, Math.Max(1, points.Count / 10));
            int dim = points[0].Length;

            // --- k-means++ (cosine distance) seeding ---
            var rnd = _rng;
            var first = points[rnd.Next(points.Count)];
            res.Add((float[])first.Clone());

            while (res.Count < k)
            {
                // distance^2 to nearest chosen centroid
                var d2 = new double[points.Count];
                double sum = 0;
                for (int i = 0; i < points.Count; i++)
                {
                    var p = points[i];
                    double best = 1.0; // cosine distance = 1 - cos
                    foreach (var c in res)
                    {
                        var d = 1.0 - Cosine(c, p);
                        if (d < best) best = d;
                    }
                    d2[i] = best * best;
                    sum += d2[i];
                }
                if (sum <= 1e-12) break;
                double r = rnd.NextDouble() * sum;
                for (int i = 0; i < points.Count; i++)
                {
                    r -= d2[i];
                    if (r <= 0)
                    {
                        res.Add((float[])points[i].Clone());
                        break;
                    }
                }
            }
            // 3 iterations
            for (int it = 0; it < 3; it++)
            {
                var clusters = Enumerable.Range(0, k).Select(_ => new List<float[]>()).ToList();
                foreach (var p in points)
                {
                    if (p == null) continue; // belt-and-suspenders
                    int bi = 0; double bd = double.MaxValue;
                    for (int ci = 0; ci < k; ci++)
                    {
                        var d = 1 - Cosine(res[ci], p);
                        if (d < bd) { bd = d; bi = ci; }
                    }
                    clusters[bi].Add(p);
                }
                for (int ci = 0; ci < k; ci++)
                {
                    if (clusters[ci].Count == 0) continue;
                    var mean = new float[res[ci].Length];
                    foreach (var p in clusters[ci])
                        for (int d = 0; d < mean.Length; d++) mean[d] += p[d];
                    for (int d = 0; d < mean.Length; d++) mean[d] /= Math.Max(1, clusters[ci].Count);
                    res[ci] = mean;
                }
            }
            return res;
        }

        private static float Cosine(float[] a, float[] b)
        {
            if (a == null || b == null || a.Length != b.Length) return 0f;
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            var d = Math.Sqrt(na) * Math.Sqrt(nb) + 1e-9;
            return (float)(dot / d);
        }

        public byte[] Snapshot()
        {
            var payload = new
            {
                audioUnits = _audioUnits.Select(t => new { t.unit.TsStartMs, t.unit.TsEndMs, t.unit.Prosody.PitchHz }).Take(128).ToList(),
                imagePatches = _imagePatches.Select(t => new { t.patch.TsMs, t.patch.Width, t.patch.Height }).Take(128).ToList()
            };
            return JsonSerializer.SerializeToUtf8Bytes(payload);
        }
  



        private static void OnlineMeanUpdate(ref float[] c, ref int n, float[] x)
        {
            if (n == 0) { c = x.ToArray(); n = 1; return; }
            n++;
            var eta = 1f / n;
            for (int i = 0; i < c.Length && i < x.Length; i++)
                c[i] = c[i] + eta * (x[i] - c[i]);
        }

        // Public: learn label from an embedding
        public void LearnSource(float[] emb, string label)
        {
            if (string.IsNullOrWhiteSpace(label)) return;
            if (!_src.TryGetValue(label, out var s))
                s = (new float[emb.Length], 0);
            OnlineMeanUpdate(ref s.c, ref s.n, emb);
            _src[label] = s;
        }

        // Public: predict the most likely label for an embedding
        public string PredictSource(float[] emb, float minCos = 0.28f)
        {
            string best = "unknown"; double bestCos = double.NegativeInfinity;
            foreach (var kv in _src)
            {
                var c = kv.Value.c;
                if (c is null || c.Length != emb.Length) continue;
                // cosine
                double dot = 0, na = 0, nb = 0;
                for (int i = 0; i < emb.Length; i++) { dot += emb[i] * c[i]; na += emb[i] * emb[i]; nb += c[i] * c[i]; }
                var cos = dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-9);
                if (cos > bestCos) { bestCos = cos; best = kv.Key; }
            }
            return (bestCos >= minCos) ? best : "unknown";
        }

        public void NoteOverlap(string src, bool weYielded)
        {
            if (!_overlap.TryGetValue(src, out var s)) s = (0, 0, 0);
            s.seen++;
            if (weYielded) s.yielded++;
            s.yieldRate = (s.yielded + 1.0) / (s.seen + 2.0); // laplace smooth
            _overlap[src] = s;

            // adapt minimum silence: if we’re often yielding to client, increase window a bit; else shrink
            if (string.Equals(src, "awareness:client", StringComparison.OrdinalIgnoreCase))
                _minSilenceMs = (int)Math.Clamp(400 + 800 * s.yieldRate, 200, 1200);
        }

        public bool ShouldYieldFromOverlap(string src)
        {
            if (!_overlap.TryGetValue(src, out var s)) return string.Equals(src, "awareness:client", StringComparison.OrdinalIgnoreCase);
            // default: yield to client if we historically needed to; rarely yield to youtube/self
            return s.yieldRate >= 0.5 || string.Equals(src, "awareness:client", StringComparison.OrdinalIgnoreCase);
        }

        // tweak MinSilence with a temporary scale
        public void ApplyCuriosity(long nowMs, float silenceScale01, int durationMs)
        {
            _curiositySilenceScale = Math.Clamp(silenceScale01, 0.6f, 1f); // never below 60%
            _curiosityUntilMs = nowMs + Math.Max(500, durationMs);
        }

        // modify existing:
        public int MinSilenceBeforeSpeakMs()
        {
            int baseMs = _minSilenceMs;
            if (DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() < _curiosityUntilMs)
                baseMs = (int)Math.Round(baseMs * _curiositySilenceScale);

            // Boredom encourages quicker “remembering”
            baseMs = (int)Math.Round(baseMs * (1.0 - 0.15 * _boredom)); // up to -15%
            return baseMs;
        }

        public float Novelty(float[] emb)
        {
            if (emb == null || emb.Length == 0 || _audioCentroids.Count == 0) return 1f;
            double maxCos = 0;
            foreach (var c in _audioCentroids)
                maxCos = Math.Max(maxCos, Cosine(c, emb));
            return (float)(1.0 - Math.Clamp(maxCos, 0.0, 1.0)); // 0=new-like, 1=very novel
        }

        public void SetRoiJoint(float[] jointNorm, long nowMs)
        {
            if (jointNorm == null || jointNorm.Length == 0) return;
            lock (_roiLock)
            {
                if (_lastRoiJoint == null || _lastRoiJoint.Length != jointNorm.Length)
                    _lastRoiJoint = new float[jointNorm.Length];
                Array.Copy(jointNorm, _lastRoiJoint, jointNorm.Length);
                _lastRoiMs = nowMs;
            }
        }
        public bool TryGetRoiJoint(long nowMs, out float[]? joint, out float freshness01)
        {
            lock (_roiLock)
            {
                if (_lastRoiJoint == null)
                {
                    joint = null; freshness01 = 0f; return false;
                }
                var age = Math.Max(0, nowMs - _lastRoiMs);
                freshness01 = Math.Clamp(1f - (age / (float)ROI_DECAY_MS), 0f, 1f);
                 if (freshness01 > 0f)
                {
                    var copy = new float[_lastRoiJoint.Length];
                    Array.Copy(_lastRoiJoint, copy, copy.Length);
                    joint = copy;
                    return true;
                }
                joint = null;
                return false;
            }
        }
        private static float CosineSafe(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
        {
            if (a.Length != b.Length || a.Length == 0) return 0f;
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            return (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-9));
        }

        private float JointNovelty(float[] v)
        {
            if (_jointRing.Count == 0) return 1f;
            double maxCos = 0;
            foreach (var (j, _) in _jointRing)
                maxCos = Math.Max(maxCos, CosineSafe(v, j));
            return (float)(1.0 - Math.Clamp(maxCos, 0.0, 1.0));
        }

    }

    public interface IGraphStartupBarrier
    {
        Task WhenReady { get; }
        bool IsReady { get; }
        void SignalReady();
    }
    public sealed class GraphStartupBarrier : IGraphStartupBarrier
    {
        private readonly TaskCompletionSource _tcs = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public Task WhenReady => _tcs.Task;
        public bool IsReady => _tcs.Task.IsCompleted;
        public void SignalReady() => _tcs.TrySetResult();
    }



}
    public sealed class GraphPredictionEdgeSink : IPredictionEdgeSink
{
    private readonly InMemoryGraph _graph;
    private readonly IBatchingEdgeStore? _edges;
        private readonly ILogger<GraphPredictionEdgeSink> _log;

        public GraphPredictionEdgeSink(InMemoryGraph _graph,IBatchingEdgeStore? edges, ILogger<GraphPredictionEdgeSink> log)
        {
        this._graph = _graph;
            _edges = edges;
            _log = log;
        }

        public void Save(long tMs, float[] z, float[] zHat, float error, string? tag = null)
        {
            if (_edges == null)
            {
                _log.LogDebug("No IBatchingEdgeStore available; skipping predict edge persist.");
                return;
            }

            string zId = "z:" + FastHash(z);
            string hatId = "zhat:" + FastHash(zHat);

            // nodes (lightweight) + edge with weight=prediction error
            _ = _edges.UpsertNodeAsync(zId, "state", tMs);
            _ = _edges.UpsertNodeAsync(hatId, "state", tMs);
        _ = _graph.ReinforceEdgeAsync(zId, hatId, "predicts_next", error, tMs);
        //_ = _edges.UpsertEdgeAsync(zId, hatId, "predicts_next", error, tMs, 1);
        }

        private static string FastHash(float[] v)
        {
            unchecked
            {
                ulong h = 1469598103934665603UL;
                int n = Math.Min(12, v?.Length ?? 0);
                for (int i = 0; i < n; i++)
                {
                    var bits = BitConverter.SingleToInt32Bits(v[i]);
                    h ^= (uint)bits; h *= 1099511628211UL;
                }
                return h.ToString("x16");
            }
        }
    }
public sealed class WorkingGraphCheckpointService : IHostedService, IDisposable
{
    private readonly InMemoryGraph _graph;
    private readonly IMemoryStore _mem;
    private readonly ILogger<WorkingGraphCheckpointService> _log;
    private readonly IGraphStartupBarrier _gate;
    private Timer? _timer;
    private Func<Task>? _snapshotHandler;
    private readonly Cortex _cortex;
    private int _snapBusy = 0;
    private long _lastSnapMs = 0;
    private const int MinSnapGapMs = 1500;
    public WorkingGraphCheckpointService(
        InMemoryGraph graph,
        IMemoryStore mem,
        ILogger<WorkingGraphCheckpointService> log,
        IGraphStartupBarrier gate,
    Cortex cortex)
    {
        _graph = graph;
        _mem = mem;
        _log = log;
        _gate = gate;
        _cortex = cortex;
    }
    public async Task StartAsync(CancellationToken ct)
    {
        _log.LogInformation("[GRAPH STATE LOADING]");
        // Try DB snapshot first (your existing rows)
        var rows = await _mem.GetRangeAsync(MACKDEV.AI.Persistence.Modality.Text, "graph", "global", null, null, 1, ct);
        var snapRow = rows.OrderByDescending(r => r.TsEndMs).FirstOrDefault();

        // Try V2 from file; else fallback to V1 DB blob
        var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var v2ok = await ActiveMindSnapshotV2.TryRestoreAsync(
            _graph,
            _cortex.Thought,
            _cortex.RewardScaler,
            _cortex.Oscillator,
            ActiveMindSnapshotV2.DefaultPath,
            now);
        if (!v2ok && snapRow?.Blob is { Length: > 0 })
        {
            try { _graph.ImportSnapshotV1(snapRow.Blob); } catch { }
        }

        _gate.SignalReady();
        _log.LogInformation("[GRAPH STATE LOADED MIND STARTED]");

        _snapshotHandler = async () =>
        {
            if (Interlocked.Exchange(ref _snapBusy, 1) == 1) return;
            try
            {
                var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                if (now - Interlocked.Read(ref _lastSnapMs) < MinSnapGapMs) return;

                // DB V1
                var bytes = _graph.ExportSnapshotV1();
                var row = MemRows.GraphSnapshot(bytes, now);
                await _mem.SaveAsync(row);

                // File V2
                await ActiveMindSnapshotV2.SaveAsync(_graph, _cortex.Thought, _cortex.RewardScaler, _cortex.Oscillator,
                                                     ActiveMindSnapshotV2.DefaultPath, now);
                Interlocked.Exchange(ref _lastSnapMs, now);
            }
            finally { Interlocked.Exchange(ref _snapBusy, 0); }
        };

        _graph.SnapshotHint += OnSnapshotHint;
        _timer = new Timer(_ => _ = _snapshotHandler?.Invoke(), null,
            TimeSpan.FromMinutes(1), TimeSpan.FromMinutes(1));
    }

    private void OnSnapshotHint()
    {
        // coalesce bursty hints
        var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        if (now - Interlocked.Read(ref _lastSnapMs) >= MinSnapGapMs)
            _ = _snapshotHandler?.Invoke();
    }
    public async Task StopAsync(CancellationToken ct)
    {
        if (_snapshotHandler != null) _graph.SnapshotHint -= OnSnapshotHint;
        _timer?.Dispose();

        // Safe null-guarded invoke
        var handler = _snapshotHandler;
        if (handler != null)
        {
            try { await handler(); } catch { }
        }

        await SaveAsync();
    }

    private async Task SaveAsync()
    {
        try
        {
            var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

            // DB V1
            var bytes = _graph.ExportSnapshotV1();
            var row = MemRows.GraphSnapshot(bytes, now);
            await _mem.SaveAsync(row);

            // File V2 (mirror StartAsync handler)
            await ActiveMindSnapshotV2.SaveAsync(
                _graph,
                _cortex.Thought,
                _cortex.RewardScaler,
                _cortex.Oscillator,
                ActiveMindSnapshotV2.DefaultPath,
                now);
        }
        catch (Exception ex)
        {
            _log.LogWarning(ex, "WorkingGraph checkpoint failed");
        }
    }

    public void Dispose() => _timer?.Dispose();

}
namespace MACKDEV
{
    using MACKDEV.AI;
    using MACKDEV.AI.Persistence;
    using static MACKDEV.AI.Persistence.MemoryFlags;

    public static class MemRetention
    {
        static float Clamp(float x, float min, float max) => x < min ? min : (x > max ? max : x);
        static float Clamp01(float x) => x < 0f ? 0f : (x > 1f ? 1f : x);

        public static AIMemory WithRetention(this AIMemory m, float score, MemoryFlags flags = MemoryFlags.None)
        {
            m.RetentionScore = Math.Clamp(score, 0f, 1f);
            m.Flags |= (int)flags;
            return m;
        }

        public static float ScoreAudioUnit(string sourceRef, in Prosody pros, float[] emb, float novelty)
        {
            float src = sourceRef.EndsWith(":client") ? 0.8f : sourceRef.EndsWith(":youtube") ? 0.5f : 0.3f;
            float loud = Math.Clamp(pros.EnergyRms * 4f, 0f, 1f);
            float pitch = Math.Clamp(pros.PitchHz / 300f, 0f, 1f);
            return MathF.Min(1f, 0.45f * src + 0.25f * loud + 0.15f * pitch + 0.15f * novelty);
        }

        public static float ScoreImagePatch(VisionPatch p, float[] emb)
        {
            // Size proxy (favor larger patches on screen)
            float size = Clamp((float)(Math.Log10(1.0 + (double)p.Width * p.Height) / 7.0), 0f, 1f);

            // Texture/contrast proxy from embedding variance (VisionEmbed is normalized 64-D)
            float mean = 0f; for (int i = 0; i < emb.Length; i++) mean += emb[i];
            mean /= emb.Length;
            float var = 0f; for (int i = 0; i < emb.Length; i++) { float d = emb[i] - mean; var += d * d; }
            var /= emb.Length;
            float texture = Clamp(var * 3f, 0f, 1f);

                        return Clamp01(0.6f * size + 0.4f * texture + 0.02f); // +0.02 bias toward image retention

        }
    }
}



namespace MACKDEV.AI
{
    using System;
    using System.Collections.Generic;
    public partial class InMemoryGraph
    {
        // Lightweight historical buffers (read-only seeds for working context)
        private readonly List<(float[] emb, VisionPatch patch)> _histImages = new();
        private readonly List<(string? id, float[] emb, AudioUnit unit)> _histAudio = new();

        public void SeedHistoricalImagePatch(VisionPatch patch, float[] emb)
        {
            if (emb == null || emb.Length == 0) return;
            _histImages.Add((emb, patch));
        }

        public void SeedHistoricalAudioUnit(AudioUnit unit, float[] emb, string? id = null)
        {
            if (emb == null || emb.Length == 0) return;
            _histAudio.Add((id, emb, unit));
        }



        public bool TryGetAudioEmbedding(string id, out float[] embedding, out long t0, out long t1)
        {
            for (int i = _histAudio.Count - 1; i >= 0; i--)
            {
                var (aid, emb, unit) = _histAudio[i];
                if (aid == id) { embedding = emb; t0 = unit.TsStartMs; t1 = unit.TsEndMs; return true; }
            }
            for (int i = _audioUnits.Count - 1; i >= 0; i--)
            {
                var t = _audioUnits[i];
                if (t.id == id) { embedding = t.emb; t0 = t.unit.TsStartMs; t1 = t.unit.TsEndMs; return true; }
            }
            embedding = Array.Empty<float>(); t0 = t1 = 0; return false;
        }
    }
}


namespace MACKDEV.AI
{
    using System;
    using System.Collections.Generic;
    using System.Linq;
    public partial class InMemoryGraph
    {
        private readonly Dictionary<string, (float act, long ts)> _activation = new();
        private const float ActDecayHalfLifeMs = 4000f;
        private const int ActCap = 256;

        public float BoostActivation(string id, float delta, long nowMs)
        {
            if (string.IsNullOrWhiteSpace(id)) return 0f;
            if (!_activation.TryGetValue(id, out var a)) a = (0f, nowMs);
            var decayed = (float)(a.act * Math.Pow(0.5, (nowMs - a.ts) / ActDecayHalfLifeMs));
            var next = MathF.Min(1f, MathF.Max(0f, decayed + delta));
            _activation[id] = (next, nowMs);
            if (_activation.Count > ActCap)
            {
                foreach (var k in _activation.OrderBy(kv => kv.Value.act).Take(_activation.Count - ActCap).Select(kv => kv.Key).ToList())
                    _activation.Remove(k);
            }
            return next;
        }

        public IEnumerable<string> TopActive(int k, long nowMs, float minAct = 0.15f)
        {
            return _activation
                .Select(kv => (id: kv.Key, act: (float)(kv.Value.act * Math.Pow(0.5, (nowMs - kv.Value.ts) / ActDecayHalfLifeMs))))
                .Where(x => x.act >= minAct)
                .OrderByDescending(x => x.act)
                .Take(k)
                .Select(x => x.id);
        }
    }
}
namespace MACKDEV.AI
{
    using Microsoft.Extensions.Hosting;
    using Microsoft.Extensions.Logging;
    using Persistence;
    using Memory;
    using GraphAwareRetrieval;

    public sealed class NeighborhoodSweeperService : BackgroundService
    {
        private readonly Random _rng = new(1234);
        private readonly InMemoryGraph _graph;
        private readonly IMemoryStore _mem;
        private readonly IBatchingEdgeStore? _edges;
        private readonly CognitiveOscillator _osc;
        private readonly ILogger<NeighborhoodSweeperService> _log;
        private double _wRecency = 0.60, _wNovel = 0.15; // local scheduler gates
        private readonly IJointProjector _joint;
        private readonly IGraphNeighborhoodExpander _expander;

        public NeighborhoodSweeperService(IGraphNeighborhoodExpander _GraphNeighborhoodExpander,InMemoryGraph g, IMemoryStore mem, IBatchingEdgeStore? edges,
            CognitiveOscillator osc, ILogger<NeighborhoodSweeperService> log, IJointProjector joint)
        { _graph = g; _mem = mem; _edges = edges; _osc = osc; _log = log; _joint = joint;_expander = _GraphNeighborhoodExpander; }

        protected override async Task ExecuteAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                var now = DateTimeOffset.UtcNow;
                // 1) pick hot anchors
                var anchors = _graph.TopHot(count: 6);
                if (anchors.Count > 0)
                {
                    var seedIds = anchors.Select(a => a.Id).ToArray();
                    var ctx = new RankContext { NowUtc = now };
                    // 2) dip into DB
                    var hoods = await _expander.ExpandAsync(seedIds, perSeedBudget: 4, ctx, ct);
                    // 3) hydrate in memory
                    foreach (var hood in hoods)
                        _graph.UpsertNeighborhood(hood.SeedId, hood.Neighbors, now);
                }
                await Task.Delay(2000, ct);
            }
        }
    }
}
namespace MACKDEV.AI
{
    using Microsoft.Extensions.Hosting;
    using Microsoft.Extensions.Logging;
    using Persistence;
    using Memory;

    public sealed class GraphExplorerService : BackgroundService
    {
        private readonly Random _rng = new(1234);
        private readonly InMemoryGraph _g;
        private readonly IMemoryStore _mem;
        private readonly IBatchingEdgeStore? _edges;
        private readonly CognitiveOscillator _osc;
        private readonly ILogger<GraphExplorerService> _log;
        private double _wRecency = 0.60, _wNovel = 0.15; // local scheduler gates
        private readonly IJointProjector _joint;

        public GraphExplorerService(InMemoryGraph g, IMemoryStore mem, IBatchingEdgeStore? edges,
            CognitiveOscillator osc, ILogger<GraphExplorerService> log, IJointProjector joint)
        { _g = g; _mem = mem; _edges = edges; _osc = osc; _log = log; _joint = joint; }

        protected override async Task ExecuteAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                    var phase = _osc.Value01(now);
                    // Alternate modes: recency (phase<0.5) vs novelty (phase>=0.5)
                    if (phase < 0.5f) await RecencyWalkAsync(now, ct);
                    else await NoveltyWalkAsync(now, ct);
                }
                catch (OperationCanceledException) { }
                catch (Exception ex) { _log.LogWarning(ex, "GraphExplorer tick error"); }
                await Task.Delay(650, ct);
            }
        }
        private static float Cos(float[] a, float[] b)
        {
            double dot = 0, na = 0, nb = 0;
            int n = Math.Min(a?.Length ?? 0, b?.Length ?? 0);
            for (int i = 0; i < n; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            return (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-9));
        }
        private long _lastRecencyWalkMs = 0;

        private async Task RecencyWalkAsync(long now, CancellationToken ct)
        {
            // Gate by scheduler weight + cooldown
            if (ct.IsCancellationRequested) return;
            if (Random.Shared.NextDouble() >= _wRecency) return;
            if (now - _lastRecencyWalkMs < 1200) return; // ~1.2s cooldown
            _lastRecencyWalkMs = now;

            const int MaxAnchors = 6;
            const int NeighborsPerAnchor = 4;
            const int MaxTotalNeighbors = 24;

            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            int anchors = 0, totalNeighbors = 0;

            foreach (var id in _g.RecentAudioIds(now - 45_000, max: MaxAnchors))
            {
                if (anchors >= MaxAnchors) break;
                if (!seen.Add(id)) continue;

                if (!_g.TryGetAudioEmbedding(id, out var emb, out var t0, out var t1))
                    continue;

                ct.ThrowIfCancellationRequested();

                // Over-sample, then score/trim
                var near = await _mem.GetNearestByEmbeddingAsync(
                    emb, Modality.Audio,
                    topK: NeighborsPerAnchor * 2,
                    sinceMs: now - 4 * 3600_000,
                    minCosine: 0.65f, ct: ct);

                var scored = new List<(float score, string nid, float[] nemb, long n0, long n1)>();
                foreach (var m in near)
                {
                    if (m?.Embed == null) continue;
                    if (string.IsNullOrEmpty(m.Id)) continue;
                    if (string.Equals(m.Id, id, StringComparison.OrdinalIgnoreCase)) continue;
                    if (!seen.Add(m.Id)) continue;

                    // Simple score: cosine + recency + retention
                    var cos = Cos(_joint.ToJoint(Modality.Audio, m.Embed), _joint.ToJoint(Modality.Audio, emb));
                    var rec = 1f / (1f + (float)Math.Exp((now - m.TsEndMs) / 20000f)); // 0..1
                    var keep = m.RetentionScore;                                       // 0..1-ish
                    var s = 0.60f * cos + 0.25f * rec + 0.15f * keep;
                    scored.Add((s, m.Id, m.Embed, m.TsStartMs, m.TsEndMs));
                }

                foreach (var (_, nid, nemb, n0, n1) in scored.OrderByDescending(x => x.score)
                                                             .Take(NeighborsPerAnchor))
                {
                    _g.SeedHistoricalAudioUnit(
                        new AudioUnit { TsStartMs = n0, TsEndMs = n1, Prosody = new Prosody(0, 0, 0, 0) },
                        nemb, nid);

                    if (_edges != null)
                    {
                        // Distance-weighted edge (newer => stronger)
                        var dt = Math.Max(0, now - n1);
                        var w = 0.20f + 0.40f * MathF.Exp(-dt / 8000f); // ~0.2..0.6

                        await _g.ReinforceEdgeAsync(id, nid, "walk", w, now);
                        await _g.ReinforceEdgeAsync(nid, id, "walk", w * 0.6f, now); // weaker reverse
                    }

                    if (++totalNeighbors >= MaxTotalNeighbors) break;
                }

                anchors++;
                if (totalNeighbors >= MaxTotalNeighbors) break;
            }
        }

        private long _lastNovelWalkMs = 0;
        private readonly Dictionary<string, long> _affordCooldownMs = new(StringComparer.OrdinalIgnoreCase);

        private async Task NoveltyWalkAsync(long now, CancellationToken ct)
        {
            // 1) scheduler gate (novelty) + basic cooldown
            if (ct.IsCancellationRequested) return;
            if (Random.Shared.NextDouble() >= _wNovel) return;
            if (now - _lastNovelWalkMs < 1500) return;
            _lastNovelWalkMs = now;

            // 2) pick an affordance key recently observed
            var fresh = _g.GetRecentAffordanceKeys(now, 1500);
            if (fresh.Count == 0) return;
            var pick = fresh.ElementAt(_rng.Next(fresh.Count));

            // per-affordance cooldown
            if (_affordCooldownMs.TryGetValue(pick, out var last) && now - last < 2000) return;
            _affordCooldownMs[pick] = now;

            // 3) ensure node exists
            var affId = $"afford:{pick}";
            if (_edges != null) await _edges.UpsertNodeAsync(affId, "afford", now);

            // 4) link a few recent audio ids with distance-weighted strength, both ways
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            int linked = 0;
            foreach (var id in _g.RecentAudioIds(now - 60_000, max: 8))
            {
                if (ct.IsCancellationRequested) break;
                if (!seen.Add(id)) continue;

                var endMs = _g.GetAudioEndMs(id);
                var dt = Math.Max(0, now - endMs);
                // nearer in time -> stronger (0.15..0.65-ish)
                var signal = 0.15f + 0.5f * MathF.Exp(-dt / 6000f);

                await _g.ReinforceEdgeAsync(id, affId, "afford-walk", signal, now);
                await _g.ReinforceEdgeAsync(affId, id, "afford-walk", signal * 0.6f, now);

                if (++linked >= 4) break; // cap fan-out
            }

            // 5) (optional) seed a couple units so the planner can grab them immediately
            int seeded = 0;
            foreach (var id in _g.RecentAudioIds(now - 60_000, max: 6))
            {
                if (seeded >= 2) break;
                if (_g.TryGetAudioEmbedding(id, out var emb, out var t0, out var t1))
                {
                    _g.SeedHistoricalAudioUnit(
                        new AudioUnit { TsStartMs = t0, TsEndMs = t1, Prosody = new Prosody(0, 0, 0, 0) }, emb, id);
                    seeded++;
                }
            }
        }
    }
}

namespace GraphAwareRetrieval
{
    using GraphAwareRetrieval;
    using MACKDEV.AI;
    using MACKDEV.AI.Persistence;

    public interface ITopicSurge
    {
        Task SurgeTopicAsync(string topic, int topK, CancellationToken ct);
    }

    public sealed class TopicSurge : ITopicSurge
    {
        private readonly IVectorSearch _vector;
        private readonly IGraphFeatureProvider _features;
        private readonly IWorkingSet _workingSet;
        private readonly InMemoryGraph _graph;
        private readonly IMemoryStore _mem;
        private readonly IJointProjector _joint;
        private readonly IClock _clock;

        public TopicSurge(
            IVectorSearch vector,
            IGraphFeatureProvider features,
            IWorkingSet workingSet,
            InMemoryGraph graph,
            IMemoryStore mem,
            IJointProjector joint,
            IClock clock)
        {
            _vector = vector;
            _features = features;
            _workingSet = workingSet;
            _graph = graph;
            _mem = mem;
            _joint = joint;
            _clock = clock;
        }

        public async Task SurgeTopicAsync(string topic, int topK, CancellationToken ct)
        {
            if (string.IsNullOrWhiteSpace(topic)) return;

            // --- 1) Try concept centroid first (audio centroid is best general anchor)
            float[]? q = null;
            if (_graph.TryGetConceptCentroid($"concept:{topic}", Modality.Audio, out var cAudio)) q = cAudio;
            else if (_graph.TryGetConceptCentroid($"concept:{topic}", Modality.Image, out var cImg)) q = _joint.ToJoint(Modality.Image, cImg);
            // Fallback: text vector search if we don't have a centroid yet
            IReadOnlyList<ScoredCandidate> hits;
            if (q != null && q.Length > 0)
            {
                var qj = _joint.ToJoint(Modality.Audio, q); // ensure joint space
                hits = await _vector.SearchAsync(qj, Math.Max(16, topK), ct);
            }
            else
            {
                hits = await _vector.SearchAsync(topic, Math.Max(16, topK), ct);
            }

            if (hits == null || hits.Count == 0) return;

            // --- 2) Graph features to bias for "sticky" items
            var ids = hits.Select(h => h.Id).Where(s => !string.IsNullOrWhiteSpace(s)).Distinct(StringComparer.Ordinal).ToArray();
            var feats = await _features.GetFeaturesAsync(ids, new RankContext { NowUtc = _clock.UtcNow }, ct);

            var ranked = hits.Select(h =>
            {
                feats.TryGetValue(h.Id, out var g); g ??= new GraphFeatures();
                var deg = Math.Max(g.NeighborCountIn, g.NeighborCountOut);
                var s = 0.50f * h.VectorScore
                      + 0.25f * g.RetentionScore
                      + 0.15f * g.MemoryRecency
                      + 0.10f * MathF.Log(1 + deg);
                return (score: s, id: h.Id);
            })
            .OrderByDescending(x => x.score)
            .Take(Math.Min(topK, 64))
            .Select(x => x.id)
            .ToArray();

            // --- 3) Light admission to working set
            await _workingSet.UpsertIdsAsync(ranked, ct);

            // --- 4) Optional: backfill a few historical audio units from DB (diverse by time)
            // Pull 1 from "recent day", 1 from "last month", 1 older
            var now = _clock.UtcNow.ToUnixTimeMilliseconds();
            foreach (var (lo, hi, take) in new[] {
                (now - 24*3600_000L, now, 6),                 // last day
                (now - 40*24*3600_000L, now - 24*3600_000L, 6), // last ~month
                (0L, now - 40*24*3600_000L, 6)                  // older
            })
            {
                ct.ThrowIfCancellationRequested();
                // NEW (Option B): fetch exact rows by ids using existing EF API
 var rows = await _mem.GetByIdsAsync(ids, ct);
 foreach (var r in rows)
 {
     // Audio: reconstruct unit + embed and seed into historical pool
     if (MemRows.TryAsAudioUnit(r, out var unit, out var emb) && emb is { Length: > 0 })
     {
                        // Don’t bloat the live pool; seed historical so planners can latch immediately
                        _graph.SeedHistoricalAudioUnit(unit, emb, r.Id);
         continue;
     }

     // Image: seed as historical visual (if you store image patches here)
     if (r.Modality == Modality.Image && r.Embed is { Length: > 0 })
     {
         // If you keep JPEGs in Blob, you can hydrate VisionPatch as needed
         var patch = new VisionPatch
         {
             TsMs = r.TsEndMs,
             Width = 0,  // set if you store it in MetaJson
             Height = 0, // set if you store it in MetaJson
             Jpeg = r.Blob
         };
                        _graph.ObserveImagePatch(patch, r.Embed);
         continue;
     }

     // Text or other modalities: you can bump retention/uses or ignore here
     // (No-op by default to avoid over-hydration)
 }
            }
        }
    }
}
namespace GraphAwareRetrieval
{
    using global::GraphAwareRetrieval;
    using Microsoft.Data.SqlClient;
    using System;
    using System.Collections.Generic;
    using System.Linq;
    using System.Threading;
    using System.Threading.Tasks;
    using System.Data;
    public static class InMemoryNeighborhoodExtensions
    {
        // Minimal touch: ensure neighbor node is present, set a light retention,
        // connect an edge to the seed with provided weight.
        public static void UpsertNeighborhood(this InMemoryGraph graph,
            string seedId,
            IReadOnlyList<GraphNeighbor> neighbors,
            DateTimeOffset now)
        {
            foreach (var n in neighbors)
            {
                graph.UpsertFeatures(n.Id, new GraphFeatures
                {
                    Uses = 0,
                    RetentionScore = n.RetentionScore ?? 0.35f,
                    MemoryRecency = 0.6f,
                    EdgeInWeight = 0,
                    EdgeOutWeight = 0,
                    NeighborCountIn = 0,
                    NeighborCountOut = 0
                });

                graph.UpsertEdge(seedId, n.Id, n.Weight, now);
            }
        }
    }

    public sealed record GraphNeighbor(string Id, float Weight, string? Kind, long? LastAccessedMs, float? RetentionScore);
    public sealed record GraphNeighborhood(string SeedId, IReadOnlyList<GraphNeighbor> Neighbors);

    public interface IGraphNeighborhoodExpander
    {
        Task<IReadOnlyList<GraphNeighborhood>> ExpandAsync(
            IReadOnlyCollection<string> seedIds,
            int perSeedBudget,
            RankContext ctx,
            CancellationToken ct);
    }

    public sealed class SqlGraphNeighborhoodExpander : IGraphNeighborhoodExpander
    {
        private readonly string _connString;
        private readonly ILogger<SqlGraphNeighborhoodExpander> _log;
        public SqlGraphNeighborhoodExpander(
           IConfiguration config,
           ILogger<SqlGraphNeighborhoodExpander> log)
        {
            _connString =
                config.GetConnectionString("MACKAINeuron")
                ?? config["ConnectionStrings:MACKAINeuron"]
                ?? throw new InvalidOperationException("Missing connection string 'AIMemory'. Define ConnectionStrings:AIMemory in appsettings.");
            _log = log;
        }

        // Pull both directions with TOP(@perSeedBudget) each, prioritize strongest edges.
        public async Task<IReadOnlyList<GraphNeighborhood>> ExpandAsync(
            IReadOnlyCollection<string> seedIds,
            int perSeedBudget,
            RankContext ctx,
            CancellationToken ct)
        {
            var list = new List<GraphNeighborhood>(seedIds.Count);
            if (seedIds.Count == 0) return list;

            await using var conn = new SqlConnection(_connString);
            await conn.OpenAsync(ct);

            foreach (var seed in seedIds)
            {
                ct.ThrowIfCancellationRequested();

                var neighbors = new List<GraphNeighbor>(perSeedBudget * 2);

                // OUT: seed -> neighbor
                neighbors.AddRange(await QueryNeighborsAsync(
                    conn, seed, perSeedBudget, outward: true, ct));

                // IN: neighbor -> seed
                neighbors.AddRange(await QueryNeighborsAsync(
                    conn, seed, perSeedBudget, outward: false, ct));

                // Deduplicate by Id, keep max weight
                var folded = neighbors
                    .GroupBy(n => n.Id, StringComparer.OrdinalIgnoreCase)
                    .Select(g =>
                    {
                        var best = g.OrderByDescending(x => x.Weight).First();
                        return best with { Weight = g.Max(x => x.Weight) };
                    })
                    .OrderByDescending(n => n.Weight)
                    .ToList();

                list.Add(new GraphNeighborhood(seed, folded));
            }

            return list;
        }

        private static async Task<IReadOnlyList<GraphNeighbor>> QueryNeighborsAsync(
            SqlConnection conn,
            string seedId,
            int take,
            bool outward,
            CancellationToken ct)
        {
            // outward: From=seed -> To=neighbor
            // inward : From=neighbor -> To=seed
            var sql = outward
                ? @"
SELECT TOP (@Take)
  e.EdgeWeight AS Weight,
  e.ToNodeId   AS Nid,
  n.Kind       AS Kind,
  s.LastAccessedMs,
  s.RetentionScore
FROM AIGraphEdges e
JOIN AIGraphNodes n ON n.NodeId = e.ToNodeId
LEFT JOIN AIGraphNodeStats s ON s.NodeId = e.ToNodeId
WHERE e.FromNodeId = @Seed
ORDER BY e.EdgeWeight DESC;"
                : @"
SELECT TOP (@Take)
  e.EdgeWeight AS Weight,
  e.FromNodeId AS Nid,
  n.Kind       AS Kind,
  s.LastAccessedMs,
  s.RetentionScore
FROM AIGraphEdges e
JOIN AIGraphNodes n ON n.NodeId = e.FromNodeId
LEFT JOIN AIGraphNodeStats s ON s.NodeId = e.FromNodeId
WHERE e.ToNodeId = @Seed
ORDER BY e.EdgeWeight DESC;";

            var cmd = new SqlCommand(sql, conn) { CommandType = CommandType.Text };
            cmd.Parameters.AddWithValue("@Take", take);
            cmd.Parameters.AddWithValue("@Seed", seedId);

            var list = new List<GraphNeighbor>(take);
            using var rdr = await cmd.ExecuteReaderAsync(ct);
            while (await rdr.ReadAsync(ct))
            {
                float weight = rdr["Weight"] is float f ? f : Convert.ToSingle(rdr["Weight"]);
                string nid = Convert.ToString(rdr["Nid"])!;
                string? kind = rdr["Kind"] as string;
                long? lastMs = rdr["LastAccessedMs"] is DBNull ? null : Convert.ToInt64(rdr["LastAccessedMs"]);
                float? ret = rdr["RetentionScore"] is DBNull ? null : Convert.ToSingle(rdr["RetentionScore"]);
                list.Add(new GraphNeighbor(nid, weight, kind, lastMs, ret));
            }
            return list;
        }
    }
    public interface IClock
        {
            DateTimeOffset UtcNow { get; }
        }

        public sealed class SystemClock : IClock
        {
            public DateTimeOffset UtcNow => DateTimeOffset.UtcNow;
        }

    // Vector retrieval contract (both text and embedding overloads are provided;
    // keep whichever you actually use in Cortex2).
    public interface IVectorSearch
    {
        Task<IReadOnlyList<ScoredCandidate>> SearchAsync(string query, int topK, CancellationToken ct);
        Task<IReadOnlyList<ScoredCandidate>> SearchAsync(ReadOnlyMemory<float> embedding, int topK, CancellationToken ct);
    }

    // Light container for a candidate. FinalScore is set by the ranker.
    public sealed class ScoredCandidate
    {
        public string Id { get; init; } = "";
        public float VectorScore { get; init; }
        public float FinalScore { get; set; }
        public string? Source { get; init; }
        public string? Text { get; init; }
    }

    // Already provided elsewhere in your repo: GraphFeatures (in InMemoryGraph.cs)
    // public readonly record struct GraphFeatures { ... }

    public interface IBlendedRanker
    {
        IReadOnlyList<ScoredCandidate> Rank(
            IReadOnlyList<ScoredCandidate> vectorCandidates,
            IReadOnlyDictionary<string, GraphFeatures> graphFeatures,
            CancellationToken ct = default);
    }

    public sealed class BlendedRanker : IBlendedRanker
    {
        private const float W_Vector = 0.70f;
        private const float W_Recency = 0.10f;
        private const float W_Retention = 0.05f;
        private const float W_Uses = 0.05f;
        private const float W_EdgeSignals = 0.10f;

        public IReadOnlyList<ScoredCandidate> Rank(
            IReadOnlyList<ScoredCandidate> vectorCandidates,
            IReadOnlyDictionary<string, GraphFeatures> graphFeatures,
            CancellationToken ct = default)
        {
            if (vectorCandidates == null || vectorCandidates.Count == 0)
                return Array.Empty<ScoredCandidate>();

            var vMin = vectorCandidates.Min(c => c.VectorScore);
            var vMax = vectorCandidates.Max(c => c.VectorScore);
            float Norm(float x, float min, float max) => max > min ? (x - min) / (max - min) : 0f;

            var present = vectorCandidates.Select(c => graphFeatures.TryGetValue(c.Id, out var g) ? g : new GraphFeatures()).ToArray();

            float usesMin = present.Min(g => (float)g.Uses);
            float usesMax = present.Max(g => (float)g.Uses);
            float retMin = present.Min(g => g.RetentionScore);
            float retMax = present.Max(g => g.RetentionScore);

            float eiMin = present.Min(g => g.EdgeInWeight);
            float eiMax = present.Max(g => g.EdgeInWeight);
            float eoMin = present.Min(g => g.EdgeOutWeight);
            float eoMax = present.Max(g => g.EdgeOutWeight);
            float niMin = present.Min(g => g.NeighborCountIn);
            float niMax = present.Max(g => g.NeighborCountIn);
            float noMin = present.Min(g => g.NeighborCountOut);
            float noMax = present.Max(g => g.NeighborCountOut);

            foreach (var c in vectorCandidates)
            {
                graphFeatures.TryGetValue(c.Id, out var g);
                g ??= new GraphFeatures();

                var v = Norm(c.VectorScore, vMin, vMax);
                var re = g.MemoryRecency;
                var rt = Norm(g.RetentionScore, retMin, retMax);
                var us = Norm(g.Uses, usesMin, usesMax);

                var eIn = Norm(g.EdgeInWeight, eiMin, eiMax);
                var eOut = Norm(g.EdgeOutWeight, eoMin, eoMax);
                var nIn = Norm(g.NeighborCountIn, niMin, niMax);
                var nOut = Norm(g.NeighborCountOut, noMin, noMax);
                var eSig = 0.35f * eIn + 0.35f * eOut + 0.15f * nIn + 0.15f * nOut;

                c.FinalScore = (W_Vector * v) + (W_Recency * re) + (W_Retention * rt) + (W_Uses * us) + (W_EdgeSignals * eSig);
            }

            return vectorCandidates.OrderByDescending(c => c.FinalScore).ToArray();
        }
    }


}

namespace GraphAwareRetrieval {

    using System;
    using System.Buffers;
    using System.Collections.Generic;
    using System.Collections.ObjectModel;
    using System.Data;
    using System.Linq;
    using System.Text.Json;
    using System.Threading;
    using System.Threading.Tasks;
    using Microsoft.Data.SqlClient;

    public sealed class GraphWarmSweeper : BackgroundService
    {
        private readonly InMemoryGraph _graph;
        private readonly IGraphFeatureProvider _features;
        private readonly IGraphNeighborhoodExpander _expander;
        private readonly IClock _clock;

        public GraphWarmSweeper(InMemoryGraph g, IGraphFeatureProvider f, IGraphNeighborhoodExpander e, IClock clock)
        {
            _graph = g; _features = f; _expander = e; _clock = clock;
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            while (!stoppingToken.IsCancellationRequested)
            {
                try
                {
                    var now = _clock.UtcNow;
                    var hot = _graph.TopHot(16); // expose a helper that returns top by uses/recency
                    var ids = hot.Select(h => h.Id).ToArray();

                    var ctx = new RankContext { NowUtc = now };
                    var feats = await _features.GetFeaturesAsync(ids, ctx, stoppingToken);
                    _graph.RefreshFeatures(feats); // tiny method to update local stats

                    var nbs = await _expander.ExpandAsync(ids, perSeedBudget: 4, ctx, stoppingToken);
                    foreach (var nb in nbs) _graph.UpsertNeighborhood(nb.SeedId, nb.Neighbors, now);
                }
                catch { /* swallow/log */ }

                await Task.Delay(TimeSpan.FromSeconds(15), stoppingToken); // tune
            }
        }
    }

    public interface IWorkingSet
    {
        ValueTask UpsertAsync(IReadOnlyList<ScoredCandidate> items, CancellationToken ct = default);
        IReadOnlyList<ScoredCandidate> Snapshot();
    }

    // Simple bounded LRU by Id with “topic timestamp” tagging
    public sealed class WorkingSetLRU : IWorkingSet
    {
        private readonly int _capacity;
        private readonly Dictionary<string, ScoredCandidate> _map = new(StringComparer.Ordinal);
        private readonly LinkedList<string> _lru = new();
        private readonly object _lock = new();

        public WorkingSetLRU(int capacity = 512) => _capacity = Math.Max(64, capacity);

        public ValueTask UpsertAsync(IReadOnlyList<ScoredCandidate> items, CancellationToken ct = default)
        {
            lock (_lock)
            {
                foreach (var c in items)
                {
                    if (_map.TryGetValue(c.Id, out _))
                    {
                        // refresh LRU
                        var node = _lru.Find(c.Id);
                        if (node != null) { _lru.Remove(node); }
                        _lru.AddFirst(c.Id);
                        _map[c.Id] = c;
                    }
                    else
                    {
                        _map[c.Id] = c;
                        _lru.AddFirst(c.Id);
                        if (_map.Count > _capacity)
                        {
                            var tail = _lru.Last;
                            if (tail != null)
                            {
                                _map.Remove(tail.Value);
                                _lru.RemoveLast();
                            }
                        }
                    }
                }
            }
            return ValueTask.CompletedTask;
        }

        public IReadOnlyList<ScoredCandidate> Snapshot()
        {
            lock (_lock)
            {
                // Return by current LRU order
                var list = new List<ScoredCandidate>(_map.Count);
                foreach (var id in _lru)
                {
                    if (_map.TryGetValue(id, out var c))
                        list.Add(c);
                }
                return list;
            }
        }
    }
    public sealed class NoopVectorSearch : IVectorSearch
    {
        private static readonly IReadOnlyList<ScoredCandidate> Empty =
            new ReadOnlyCollection<ScoredCandidate>(Array.Empty<ScoredCandidate>());

        public Task<IReadOnlyList<ScoredCandidate>> SearchAsync(string query, int topK, CancellationToken ct)
            => Task.FromResult(Empty);

        public Task<IReadOnlyList<ScoredCandidate>> SearchAsync(ReadOnlyMemory<float> embedding, int topK, CancellationToken ct)
            => Task.FromResult(Empty);
    }

    #region Interfaces & types expected by the ranker (mirrors from the sketch)

    public interface IGraphFeatureProvider
    {
        Task<IReadOnlyDictionary<string, GraphFeatures>> GetFeaturesAsync(
            IEnumerable<string> ids,
            RankContext ctx,
            CancellationToken ct);
    }

    public sealed record RankContext
    {
        public DateTimeOffset NowUtc { get; init; } = DateTimeOffset.UtcNow;
    }

    public sealed record NodeStats
    {
        public string Id { get; init; } = string.Empty;
        public string? Kind { get; init; }
        public long? FirstMs { get; init; }
        public long? LastMs { get; init; }
        public int Uses { get; init; }
        public int DegreeIn { get; init; }
        public int DegreeOut { get; init; }
        public DateTime? LastTouchedUtc { get; init; }
        public int MemoryCount { get; init; }
    }

    public sealed class GraphFeatures
    {
        // Per-node
        public NodeStats Node { get; init; } = new();

        // Memory features
        public float MemoryRecency { get; init; }      // 0..1
        public float RetentionScore { get; init; }     // ~0..1
        public int Uses { get; init; }               // count

        // Edge aggregates (lifetime)
        public float EdgeInWeight { get; init; }
        public float EdgeOutWeight { get; init; }
        public int NeighborCountIn { get; init; }
        public int NeighborCountOut { get; init; }

        // Recent edge aggregates (windowed)
        public float RecentEdgeInWeight { get; init; }
        public float RecentEdgeOutWeight { get; init; }
    }

    #endregion

    public sealed class SqlGraphFeatureProviderOptions
    {
        public string AIMemory { get; init; } = "[dbo].[AIMemory]";
        public string AIGraphNodes { get; init; } = "[dbo].[AIGraphNodes]";
        public string AIGraphEdges { get; init; } = "[dbo].[AIGraphEdges]";
        public string AIGraphNodeStats { get; init; } = "[dbo].[AIGraphNodeStats]"; // optional view; query falls back if absent

        public TimeSpan RecencyHalfLife { get; init; } = TimeSpan.FromHours(24);     // for MemoryRecency = 0.5^(age/hl)
        public TimeSpan RecentEdgeWindow { get; init; } = TimeSpan.FromHours(12);    // for RecentEdge* aggregations
    }

    public sealed class SqlGraphFeatureProvider : IGraphFeatureProvider
    {
        private readonly string _connectionString;
        private readonly SqlGraphFeatureProviderOptions _opt;

        public SqlGraphFeatureProvider(string connectionString, SqlGraphFeatureProviderOptions? options = null)
        {
            _connectionString = connectionString;
            _opt = options ?? new SqlGraphFeatureProviderOptions();
        }

        public async Task<IReadOnlyDictionary<string, GraphFeatures>> GetFeaturesAsync(
            IEnumerable<string> candidateIds,
            RankContext ctx,
            CancellationToken cancellationToken = default)
        {
            var ids = candidateIds?.Where(s => !string.IsNullOrWhiteSpace(s))
                                   .Select(s => s.Trim())
                                   .Distinct(StringComparer.Ordinal)
                                   .ToArray() ?? Array.Empty<string>();
            if (ids.Length == 0) return new Dictionary<string, GraphFeatures>();

            await using var conn = new SqlConnection(_connectionString);
            await conn.OpenAsync(cancellationToken).ConfigureAwait(false);

            var jsonIds = JsonSerializer.Serialize(ids);
            var nowUtc = ctx.NowUtc;
            var recentCutoffMs = nowUtc.Add(-_opt.RecentEdgeWindow).ToUnixTimeMilliseconds();

            // Fan-out in parallel
            var memTask = LoadMemoryFeaturesAsync(conn, jsonIds, nowUtc, cancellationToken);
            var nodeTask = LoadNodeStatsAsync(conn, jsonIds, cancellationToken);
            var edgeTask = LoadEdgeAggregatesAsync(conn, jsonIds, recentCutoffMs, cancellationToken);

            await Task.WhenAll(memTask, nodeTask, edgeTask).ConfigureAwait(false);

            var mem = await memTask;   // (recency, retention, uses)
            var node = await nodeTask; // NodeStats by Id
            var edge = await edgeTask; // edge aggregates by Id

            // Merge into GraphFeatures per candidate id
            var result = new Dictionary<string, GraphFeatures>(ids.Length, StringComparer.Ordinal);
            foreach (var id in ids)
            {
                result[id] = new GraphFeatures
                {
                    Node = node.GetValueOrDefault(id) ?? new NodeStats { Id = id },

                    MemoryRecency = mem.Recency.GetValueOrDefault(id),
                    RetentionScore = mem.Retention.GetValueOrDefault(id),
                    Uses = (int)mem.Uses.GetValueOrDefault(id),

                    EdgeInWeight = edge.InWeight.GetValueOrDefault(id),
                    EdgeOutWeight = edge.OutWeight.GetValueOrDefault(id),
                    RecentEdgeInWeight = edge.RecentInWeight.GetValueOrDefault(id),
                    RecentEdgeOutWeight = edge.RecentOutWeight.GetValueOrDefault(id),
                    NeighborCountIn = (int)MathF.Round(edge.InCount.GetValueOrDefault(id), MidpointRounding.AwayFromZero),
                    NeighborCountOut = (int)MathF.Round(edge.OutCount.GetValueOrDefault(id), MidpointRounding.AwayFromZero),
                };
            }

            return result;
        }

        #region AIMemory

        private static double HalfLifeDecaySeconds(TimeSpan halfLife, double ageSeconds)
        {
            // w = 0.5^(age / halfLife)
            var hl = halfLife.TotalSeconds;
            if (hl <= 0) return 1.0; // disable
            return Math.Pow(0.5, ageSeconds / hl);
        }

        private async Task<(Dictionary<string, float> Recency,
                            Dictionary<string, float> Retention,
                            Dictionary<string, float> Uses)> LoadMemoryFeaturesAsync(
            SqlConnection conn, string jsonIds, DateTimeOffset nowUtc, CancellationToken ct)
        {
            var sql = """
WITH ids AS (SELECT [value] AS Id FROM OPENJSON(@jsonIds))
SELECT m.Id,
       m.Utc,
       CAST(COALESCE(m.RetentionScore, 0) AS float) AS RetentionScore,
       CAST(COALESCE(m.Uses, 0) AS int) AS Uses
FROM {_opt.AIMemory} AS m WITH (NOLOCK)
JOIN ids ON ids.Id = m.Id;
""";

            using var cmd = new SqlCommand(sql, conn) { CommandType = CommandType.Text };
            cmd.Parameters.Add(new SqlParameter("@jsonIds", SqlDbType.NVarChar) { Value = jsonIds });

            var rec = new Dictionary<string, float>(StringComparer.Ordinal);
            var ret = new Dictionary<string, float>(StringComparer.Ordinal);
            var use = new Dictionary<string, float>(StringComparer.Ordinal);

            using var rdr = await cmd.ExecuteReaderAsync(ct).ConfigureAwait(false);
            while (await rdr.ReadAsync(ct).ConfigureAwait(false))
            {
                var id = rdr.GetString(0);
                var utc = rdr.GetDateTime(1);
                var rsc = Convert.ToSingle(rdr.GetDouble(2));
                var uses = rdr.GetInt32(3);

                var ageSec = Math.Max(1.0, (nowUtc - utc).TotalSeconds);
                var decay = (float)HalfLifeDecaySeconds(_opt.RecencyHalfLife, ageSec);

                rec[id] = decay;
                ret[id] = rsc;
                use[id] = uses;
            }

            return (rec, ret, use);
        }

        #endregion

        #region AIGraphNodes + AIGraphNodeStats

        private async Task<Dictionary<string, NodeStats>> LoadNodeStatsAsync(SqlConnection conn, string jsonIds, CancellationToken ct)
        {
            try
            {
                return await LoadNodeStatsViaViewAsync(conn, jsonIds, ct).ConfigureAwait(false);
            }
            catch (SqlException ex) when (ex.Number == 208 /* Invalid object name */)
            {
                // View not found — compute a lightweight fallback directly from base tables
                return await LoadNodeStatsFallbackAsync(conn, jsonIds, ct).ConfigureAwait(false);
            }
        }

        private async Task<Dictionary<string, NodeStats>> LoadNodeStatsViaViewAsync(SqlConnection conn, string jsonIds, CancellationToken ct)
        {
            var sql = """
WITH ids AS (SELECT [value] AS Id FROM OPENJSON(@jsonIds))
SELECT n.Id,
       n.Kind,
       CAST(COALESCE(n.FirstMs, NULL) AS bigint) AS FirstMs,
       CAST(COALESCE(n.LastMs,  NULL) AS bigint) AS LastMs,
       CAST(COALESCE(n.Uses, 0) AS int) AS Uses,
       CAST(COALESCE(s.DegreeIn,  0) AS int) AS DegreeIn,
       CAST(COALESCE(s.DegreeOut, 0) AS int) AS DegreeOut,
       s.LastTouchedUtc,
       CAST(COALESCE(s.MemoryCount, 0) AS int) AS MemoryCount
FROM {_opt.AIGraphNodes} AS n WITH (NOLOCK)
JOIN ids ON ids.Id = n.Id
LEFT JOIN {_opt.AIGraphNodeStats} AS s WITH (NOLOCK) ON s.NodeId = n.Id;
""";

            using var cmd = new SqlCommand(sql, conn) { CommandType = CommandType.Text };
            cmd.Parameters.Add(new SqlParameter("@jsonIds", SqlDbType.NVarChar) { Value = jsonIds });

            var dict = new Dictionary<string, NodeStats>(StringComparer.Ordinal);
            using var rdr = await cmd.ExecuteReaderAsync(ct).ConfigureAwait(false);
            while (await rdr.ReadAsync(ct).ConfigureAwait(false))
            {
                var id = rdr.GetString(0);
                dict[id] = new NodeStats
                {
                    Id = id,
                    Kind = rdr.IsDBNull(1) ? null : rdr.GetString(1),
                    FirstMs = rdr.IsDBNull(2) ? null : rdr.GetInt64(2),
                    LastMs = rdr.IsDBNull(3) ? null : rdr.GetInt64(3),
                    Uses = rdr.GetInt32(4),
                    DegreeIn = rdr.GetInt32(5),
                    DegreeOut = rdr.GetInt32(6),
                    LastTouchedUtc = rdr.IsDBNull(7) ? null : rdr.GetDateTime(7),
                    MemoryCount = rdr.GetInt32(8),
                };
            }
            return dict;
        }

        private async Task<Dictionary<string, NodeStats>> LoadNodeStatsFallbackAsync(SqlConnection conn, string jsonIds, CancellationToken ct)
        {
            var sql = """
WITH ids AS (SELECT [value] AS Id FROM OPENJSON(@jsonIds)),
-- in-degree/out-degree and last-touch derived from edges
edge_in AS (
    SELECT e.ToId AS Id,
           COUNT_BIG(1) AS InCount,
           MAX(COALESCE(e.LastMs, e.FirstMs)) AS LastTouchMs
    FROM {_opt.AIGraphEdges} AS e WITH (NOLOCK)
    JOIN ids ON ids.Id = e.ToId
    GROUP BY e.ToId
),
edge_out AS (
    SELECT e.FromId AS Id,
           COUNT_BIG(1) AS OutCount,
           MAX(COALESCE(e.LastMs, e.FirstMs)) AS LastTouchMs
    FROM {_opt.AIGraphEdges} AS e WITH (NOLOCK)
    JOIN ids ON ids.Id = e.FromId
    GROUP BY e.FromId
)
SELECT n.Id,
       n.Kind,
       CAST(COALESCE(n.FirstMs, NULL) AS bigint) AS FirstMs,
       CAST(COALESCE(n.LastMs,  NULL) AS bigint) AS LastMs,
       CAST(COALESCE(n.Uses, 0) AS int) AS Uses,
       CAST(COALESCE(ei.InCount,  0) AS int)  AS DegreeIn,
       CAST(COALESCE(eo.OutCount, 0) AS int)  AS DegreeOut,
       CASE WHEN COALESCE(ei.LastTouchMs, eo.LastTouchMs) IS NULL THEN NULL
            ELSE DATEADD(ms, COALESCE(ei.LastTouchMs, eo.LastTouchMs), '1970-01-01') END AS LastTouchedUtc,
       CAST(0 AS int) AS MemoryCount -- unknown mapping in fallback
FROM {_opt.AIGraphNodes} AS n WITH (NOLOCK)
JOIN ids ON ids.Id = n.Id
LEFT JOIN edge_in  AS ei ON ei.Id = n.Id
LEFT JOIN edge_out AS eo ON eo.Id = n.Id;
""";

            using var cmd = new SqlCommand(sql, conn) { CommandType = CommandType.Text };
            cmd.Parameters.Add(new SqlParameter("@jsonIds", SqlDbType.NVarChar) { Value = jsonIds });

            var dict = new Dictionary<string, NodeStats>(StringComparer.Ordinal);
            using var rdr = await cmd.ExecuteReaderAsync(ct).ConfigureAwait(false);
            while (await rdr.ReadAsync(ct).ConfigureAwait(false))
            {
                var id = rdr.GetString(0);
                dict[id] = new NodeStats
                {
                    Id = id,
                    Kind = rdr.IsDBNull(1) ? null : rdr.GetString(1),
                    FirstMs = rdr.IsDBNull(2) ? null : rdr.GetInt64(2),
                    LastMs = rdr.IsDBNull(3) ? null : rdr.GetInt64(3),
                    Uses = rdr.GetInt32(4),
                    DegreeIn = rdr.GetInt32(5),
                    DegreeOut = rdr.GetInt32(6),
                    LastTouchedUtc = rdr.IsDBNull(7) ? null : rdr.GetDateTime(7),
                    MemoryCount = rdr.GetInt32(8),
                };
            }
            return dict;
        }

        #endregion

        #region AIGraphEdges aggregates

        private sealed class EdgeAggs
        {
            public readonly Dictionary<string, float> InWeight = new(StringComparer.Ordinal);
            public readonly Dictionary<string, float> OutWeight = new(StringComparer.Ordinal);
            public readonly Dictionary<string, float> RecentInWeight = new(StringComparer.Ordinal);
            public readonly Dictionary<string, float> RecentOutWeight = new(StringComparer.Ordinal);
            public readonly Dictionary<string, float> InCount = new(StringComparer.Ordinal);
            public readonly Dictionary<string, float> OutCount = new(StringComparer.Ordinal);
        }

        private async Task<EdgeAggs> LoadEdgeAggregatesAsync(SqlConnection conn, string jsonIds, long recentCutoffMs, CancellationToken ct)
        {
            // We compute directional totals separately for readability & index friendliness
            var aggs = new EdgeAggs();

            // Inbound edges (ToId is candidate)
            {
                var sql = """
WITH ids AS (SELECT [value] AS Id FROM OPENJSON(@jsonIds))
SELECT e.ToId AS Id,
       CAST(SUM(COALESCE(e.[Weight], 1.0)) AS float) AS SumWeight,
       CAST(SUM(COALESCE(e.[Count], 1))    AS float) AS SumCount,
       CAST(SUM(CASE WHEN COALESCE(e.LastMs, e.FirstMs) >= @recentCutoffMs THEN COALESCE(e.[Weight], 1.0) ELSE 0 END) AS float) AS RecentWeight
FROM {_opt.AIGraphEdges} AS e WITH (NOLOCK)
JOIN ids ON ids.Id = e.ToId
GROUP BY e.ToId;
""";

                using var cmd = new SqlCommand(sql, conn) { CommandType = CommandType.Text };
                cmd.Parameters.Add(new SqlParameter("@jsonIds", SqlDbType.NVarChar) { Value = jsonIds });
                cmd.Parameters.Add(new SqlParameter("@recentCutoffMs", SqlDbType.BigInt) { Value = recentCutoffMs });

                using var rdr = await cmd.ExecuteReaderAsync(ct).ConfigureAwait(false);
                while (await rdr.ReadAsync(ct).ConfigureAwait(false))
                {
                    var id = rdr.GetString(0);
                    aggs.InWeight[id] = Convert.ToSingle(rdr.GetDouble(1));
                    aggs.InCount[id] = Convert.ToSingle(rdr.GetDouble(2));
                    aggs.RecentInWeight[id] = Convert.ToSingle(rdr.GetDouble(3));
                }
            }

            // Outbound edges (FromId is candidate)
            {
                var sql = """
WITH ids AS (SELECT [value] AS Id FROM OPENJSON(@jsonIds))
SELECT e.FromId AS Id,
       CAST(SUM(COALESCE(e.[Weight], 1.0)) AS float) AS SumWeight,
       CAST(SUM(COALESCE(e.[Count], 1))    AS float) AS SumCount,
       CAST(SUM(CASE WHEN COALESCE(e.LastMs, e.FirstMs) >= @recentCutoffMs THEN COALESCE(e.[Weight], 1.0) ELSE 0 END) AS float) AS RecentWeight
FROM {_opt.AIGraphEdges} AS e WITH (NOLOCK)
JOIN ids ON ids.Id = e.FromId
GROUP BY e.FromId;
""";

                using var cmd = new SqlCommand(sql, conn) { CommandType = CommandType.Text };
                cmd.Parameters.Add(new SqlParameter("@jsonIds", SqlDbType.NVarChar) { Value = jsonIds });
                cmd.Parameters.Add(new SqlParameter("@recentCutoffMs", SqlDbType.BigInt) { Value = recentCutoffMs });

                using var rdr = await cmd.ExecuteReaderAsync(ct).ConfigureAwait(false);
                while (await rdr.ReadAsync(ct).ConfigureAwait(false))
                {
                    var id = rdr.GetString(0);
                    aggs.OutWeight[id] = Convert.ToSingle(rdr.GetDouble(1));
                    aggs.OutCount[id] = Convert.ToSingle(rdr.GetDouble(2));
                    aggs.RecentOutWeight[id] = Convert.ToSingle(rdr.GetDouble(3));
                }
            }

            return aggs;
        }

        #endregion
    }

    // ------------------------------
    // Optional: SQL helpers to provision the stats view + indexes
    // ------------------------------

    public static class SqlGraphProvisioning
    {
        public const string CreateAIGraphNodeStatsView = @"\nCREATE OR ALTER VIEW [dbo].[AIGraphNodeStats] AS\nWITH edge_in AS (\n    SELECT ToId AS NodeId, COUNT_BIG(1) AS DegreeIn, MAX(COALESCE(LastMs, FirstMs)) AS LastMsIn\n    FROM [dbo].[AIGraphEdges] WITH (NOLOCK)\n    GROUP BY ToId\n),\nedge_out AS (\n    SELECT FromId AS NodeId, COUNT_BIG(1) AS DegreeOut, MAX(COALESCE(LastMs, FirstMs)) AS LastMsOut\n    FROM [dbo].[AIGraphEdges] WITH (NOLOCK)\n    GROUP BY FromId\n)\nSELECT n.Id AS NodeId,\n       CAST(COALESCE(ei.DegreeIn, 0) AS int)  AS DegreeIn,\n       CAST(COALESCE(eo.DegreeOut, 0) AS int) AS DegreeOut,\n       CASE WHEN COALESCE(ei.LastMsIn, eo.LastMsOut) IS NULL THEN NULL\n            ELSE DATEADD(ms, COALESCE(ei.LastMsIn, eo.LastMsOut), '1970-01-01') END AS LastTouchedUtc,\n       CAST(0 AS int) AS MemoryCount -- adjust if you maintain a node<->memory mapping\nFROM [dbo].[AIGraphNodes] AS n\nLEFT JOIN edge_in  AS ei ON ei.NodeId = n.Id\nLEFT JOIN edge_out AS eo ON eo.NodeId = n.Id;\n";

        public const string RecommendedIndexes = @"\n-- AIMemory: recency + ranking fields\nCREATE INDEX IF NOT EXISTS IX_AIMemory_Utc ON [dbo].[AIMemory] (Utc DESC) INCLUDE (RetentionScore, Uses);\n\n-- AIGraphEdges: directional aggregations with recency\nCREATE INDEX IF NOT EXISTS IX_AIGraphEdges_ToId_LastMs ON [dbo].[AIGraphEdges] (ToId, LastMs) INCLUDE ([Weight], [Count], FirstMs);\nCREATE INDEX IF NOT EXISTS IX_AIGraphEdges_FromId_LastMs ON [dbo].[AIGraphEdges] (FromId, LastMs) INCLUDE ([Weight], [Count], FirstMs);\n\n-- AIGraphNodes: touch-time / uses (if not already clustered)\nCREATE INDEX IF NOT EXISTS IX_AIGraphNodes_LastMs ON [dbo].[AIGraphNodes] (LastMs) INCLUDE (Kind, Uses, FirstMs);\n";
    }
}