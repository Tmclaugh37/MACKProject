
using GraphAwareRetrieval;
using MACKDEV.AI;
using MACKDEV.AI.Memory;
using MACKDEV.AI.Persistence;
using MACKDEV.Infrastructure;
using MathNet.Numerics;
using System.Security.Cryptography;
using System.Web.Razor.Parser.SyntaxTree;
using static MACKDEV.AI.InMemoryGraph;
namespace MACKDEV.Controllers
{
    public sealed class Cortex
    {
        private readonly ITopicSurge _topicSurge;
        private readonly HashSet<string> _surgedRecently = new(StringComparer.OrdinalIgnoreCase);
        private long _lastSurgeMs = 0;
        private readonly SchemaMiner _schema = new();
        public ThoughtEngine Thought => _thought;
        public IRewardScaler RewardScaler => _reward;
        public CognitiveOscillator Oscillator => _osc;
        public void ResetAudioBucketChain() => _graph.ResetAudioBucketChain();
        public event Action<MindTelemetry>? OnNeuroTelemetry;
        private readonly ThoughtEngine _thought;
        private readonly IBatchingMemoryStore _batchedMem;
        private HashSet<string> _flashFavIds = new(StringComparer.OrdinalIgnoreCase);
        private readonly IMemoryStore _mem;
        private readonly IHelper _helper;
        private readonly IBatchingEdgeStore? _edges;
        private readonly IAgentActuator? _act;
        private long _lastFlashSeedMs = 0;
        private volatile float _sceneRms = 0f;
        private AvStage? _stage;
        private readonly InMemoryGraph _graph;
        private readonly IGraphStartupBarrier _gate;
        private readonly PredictiveImagination _predict;
        private string[] _lastAfford = Array.Empty<string>();
        private long _lastSchemaPulseMs = 0;
        private const int SchemaPulseMinGapMs = 70; // ~14Hz; tune 50–120ms
        private long _lastVoiceHitMs = 0;          // updated from the audio loop (below)
        private long _lastVisionEmbedMs = 0;
        private long _lastAudioPtsProcessed = -1;
        private long _aiSpeakingUntilMs = 0;
        private long _lastUserVoiceMs = 0; 
        private const float BargeInRms = 0.04f;
        private float[]? _lastClientEmb; // cache last client unit embedding
        private readonly IJointProjector _joint;
        private CancellationTokenSource? _speakCts;
        private float[]? _lastRoiEmb;
        private long _lastRoiMs = 0;
        private float[]? _lastSelfEmb;
        private long _lastHistSeedMs = 0;
        private readonly IRewardScaler _reward;
        static double C01(double x) => Math.Max(0.0, Math.Min(1.0, x));
        static float C01f(float x) => MathF.Max(0f, MathF.Min(1f, x));
        private readonly JointSnapshotRing _jointRing = new JointSnapshotRing(dim: 16, keepMs: 180_000);
        private int _warmSeedDone = 0;
        public void UpdateSelfSignature(float[] emb) => _lastSelfEmb = emb?.ToArray();
        public event Action<short[], int>? OnSpeak;
        private Prosody? _lastHeardProsody;
        private long _lastDbDipMs = 0;
        private const int MinDipIntervalMs = 800;
        private const int DipBudgetPerTick = 6;
        private const float MinDipSim = 0.60f;
        private readonly CognitiveOscillator _osc = new();
        private readonly BeliefLedger _beliefs = new();
        private readonly ImageryEngine _imagery;
        private volatile int _restoredActive = 0; 
        private double _tempoEmaMs = 120; // conversational pacing EMA
        private double _wRecency = 0.60, _wFlash = 0.25, _wNovel = 0.15; // sum≈1

        // --- Modality balance (10-minute rolling window) -----------------------
        private readonly Queue<(long ts, MACKDEV.AI.Persistence.Modality mod)> _modalityEvents = new();
        private const long ModalityWindowMs = 10 * 60_000;

        private void RecordPersisted(MACKDEV.AI.Persistence.Modality mod, long ts)
        {
            lock (_modalityEvents)
            {
                _modalityEvents.Enqueue((ts, mod));
                PruneModalityEvents(ts);
            }
        }

        private void PruneModalityEvents(long now)
        {
            var cut = now - ModalityWindowMs;
            while (_modalityEvents.Count > 0 && _modalityEvents.Peek().ts < cut)
                _modalityEvents.Dequeue();
        }

        private (float audio, float image, float text) GetModalityShares(long now)
        {
            lock (_modalityEvents)
            {
                PruneModalityEvents(now);
                if (_modalityEvents.Count == 0) return (0f, 0f, 0f);
                int a = 0, i = 0, t = 0, n = _modalityEvents.Count;
                foreach (var e in _modalityEvents)
                    if (e.mod == MACKDEV.AI.Persistence.Modality.Audio) a++;
                    else if (e.mod == MACKDEV.AI.Persistence.Modality.Image) i++;
                    else if (e.mod == MACKDEV.AI.Persistence.Modality.Text) t++;
                return (a / (float)n, i / (float)n, t / (float)n);
            }
        }

        private float ApplyModalityBalance(float baseScore, MACKDEV.AI.Persistence.Modality mod, long ts)
        {
            var (a, i, t) = GetModalityShares(ts);
            // Target shares: bias toward Audio 0.50, Image 0.25, Text 0.25
            float target = mod == MACKDEV.AI.Persistence.Modality.Audio ? 0.50f :
                           mod == MACKDEV.AI.Persistence.Modality.Image ? 0.25f : 0.25f;
            float actual = mod == MACKDEV.AI.Persistence.Modality.Audio ? a :
                           mod == MACKDEV.AI.Persistence.Modality.Image ? i : t;
            float deficit = MathF.Max(0f, target - actual);
            // Up to +12% boost at extreme scarcity, then clamp in [0..1]
            float boosted = baseScore * (1f + 0.12f * deficit);
            return MathF.Min(1f, MathF.Max(0f, boosted));
        }
        public Cortex(
            InMemoryGraph graph,
            IHelper helper,
            IBatchingMemoryStore batchedMem,
            IMemoryStore mem,
            IGraphStartupBarrier gate,
            PredictiveImagination predict,
            IBatchingEdgeStore? edges = null,
            IAgentActuator? act = null,
            IRewardScaler? reward = null,
            IJointProjector? joint = null,
            ITopicSurge? topicSurge = null
            )
        {
            _edges = edges;
            _act = act;
            _gate = gate;
            this._graph = graph;
            _helper = helper;
            _batchedMem = batchedMem;
            _mem = mem;
            _reward = reward ?? new RewardScaler();
            _thought = new ThoughtEngine(_graph, _batchedMem);
            _joint = joint ?? new SimpleJointProjector();  // prefer injected
            _imagery = new ImageryEngine(_graph, _joint);
            _topicSurge = topicSurge ?? new TopicSurge(
                new NoopVectorSearch(), // replace with your real IVectorSearch in DI
                new SqlGraphFeatureProvider("<conn-string>"),
                new WorkingSetLRU(512),
                _graph, _mem, _joint,
                new SystemClock());
            // Enrich metrics that ThoughtEngine doesn’t know (speaking/dreaming/turn-taking)
            _thought.OnTelemetry += mt =>
            {
                var now = NowMs();

                mt.SelfTalking = now < Interlocked.Read(ref _aiSpeakingUntilMs);
                mt.DreamMode = _graph.ShouldDream(now);
                mt.YieldRateClient = _graph.YieldRateFor("awareness:client");
                mt.LastUserVoiceAgoMs = (_lastUserVoiceMs > 0) ? Math.Max(0, now - _lastUserVoiceMs) : -1;

                // --- PRIME INVENTORY ON SPIKES --------------------------------------------
                // When surprise/attention jump (and we're not talking), seed a few units
                // from durable memory into the in-RAM graph so the next action/speech
                // has richer context. Uses your Helper gate to avoid overlap.
                if (!mt.SelfTalking)
                {
                    // thresholds are mild; tweak to taste
                    bool prime = (mt.Surprise01 >= 0.55f) || (mt.Attention01 >= 0.70f) || (mt.AffordTags?.Length ?? 0) > 0;
                    if (prime)
                    {
                        _helper.RunSafeTryFire("prime:seed", minIntervalMs: 900, work: async _ =>
                        {
                            var now2 = NowMs();

                            // Prefer an audio-space intent (best for similarity scoring).
                            // If none available, SeedHistoricalIfNeededAsync() will still use
                            // retention/age, so passing null is safe.
                            var intent = _lastClientEmb;

                            await SeedHistoricalIfNeededAsync(intent, now2, CancellationToken.None);

                            // Optional: breadcrumb so you can see primes in memory timelines
                            await _batchedMem.EnqueueAsync(
                                MemRows.Thought($"prime-seed surpr={mt.Surprise01:F2} attn={mt.Attention01:F2} intent={(intent != null ? "audio" : "none")}", now2),
                                CancellationToken.None);
                        });
                    }
                }
                  // === AUTO TOPIC SURGE (debounced) =========================================
                _helper.RunSafeTryFire("surge:auto", minIntervalMs: 2500, work: async _ =>
                {
                    var now3 = NowMs();
                    var fresh = _graph.FreshTagKeys(now3, withinMs: 1200); // affordance keys you already track
                    if (fresh.Count == 0) return;
                    // naive topic pick: take the most frequent fresh afford key's tail after "t:"
                    var topic = fresh.Select(k => k.StartsWith("t:") ? k.Substring(2) : k)
                                     .GroupBy(s => s, StringComparer.OrdinalIgnoreCase)
                                     .OrderByDescending(g => g.Count())
                                     .First().Key;

                    // simple cooldown per topic
                    if (_surgedRecently.Contains(topic) && now3 - _lastSurgeMs < 15_000) return;
                    await _topicSurge.SurgeTopicAsync(topic, topK: 64, ct: CancellationToken.None);
                    _surgedRecently.Add(topic);
                    _lastSurgeMs = now3;
                });
                // <<< add this: run bounded DB dip after cognitive state is computed >>>
                _ = DbDipAsync(now, CancellationToken.None);

                OnNeuroTelemetry?.Invoke(mt);
            };
            _predict = predict ?? throw new ArgumentNullException(nameof(predict));

            _schema.OnNewRule = (a, b, conf, ts) =>
            {
                // Persist a tiny breadcrumb + graph edge so schemas become usable context
                _ = _batchedMem.EnqueueAsync(MemRows.Thought($"schema:new {a}->{b} conf={conf:F2}", ts), CancellationToken.None);

                if (_edges != null)
                {
                    var idA = $"afford:{a}";
                    var idB = $"afford:{b}";
                    _ = _edges.UpsertNodeAsync(idA, "afford", ts, usesDelta: 0);
                    _ = _edges.UpsertNodeAsync(idB, "afford", ts, usesDelta: 0);
                    // predictive edge weight scaled by confidence (0.30..0.70)
                    _ = _graph.ReinforceEdgeAsync(idA, idB, "predicts", 0.30f + 0.40f * conf, ts);
                   // _ = _edges.UpsertEdgeAsync(idA, idB, "predicts", 0.30f + 0.40f * conf, ts, 1);
                }
            };

            _schema.OnPredict = (key, conf, ts) =>
            {
                // Note prediction → BeliefLedger + lightweight predictor memory
                _beliefs.NotePrediction(key, ts, conf);
                var m = new AIMemory
                {
                    Modality = Modality.Text,
                    Source = "predictor",
                    SourceRef = "schema.afford",
                    TsStartMs = ts,
                    TsEndMs = ts + _schema.HorizonMs,
                    Text = $"predict:{key}",
                    BlobKind = "predict/schema",
                    RetentionScore = 0.35f + 0.5f * conf
                };
                _ = _batchedMem.EnqueueAsync(m, CancellationToken.None);
            };

            _schema.OnVerdict = (key, supports, ts) =>
            {
                _beliefs.NoteObservation(key, supports, ts);
                _reward.Record(supports ? 0.75 : 0.30);

                if (_edges != null)
                {
                    var body = key.Substring("schema:".Length);
                    var arrow = body.IndexOf("->");
                    var colon = body.LastIndexOf(':');
                    if (arrow > 0 && colon > arrow)
                    {
                        var a = body.Substring(0, arrow);
                        var b = body.Substring(arrow + 2, colon - (arrow + 2));
                        var idA = $"afford:{a}";
                        var idB = $"afford:{b}";

                        // new: confidence-sensitive nudge (pull confidence from retention if available)
                        float dw = supports ? +0.035f : -0.025f;
                        _ = _graph.ReinforceEdgeAsync(idA, idB, "predicts", dw, ts);
                       // _ = _edges.UpsertEdgeAsync(idA, idB, "predicts", dw, ts, 1);
                    }
                }
            };
        }
        public void LearnSourceOnly(float[] emb, string sourceRef)
        {
            _graph.LearnSource(emb, sourceRef);
        }
        private static float[] ToMono(short[] pcm16, int channels = 1)
        {
            if (pcm16 == null || pcm16.Length == 0) return Array.Empty<float>();
            if (channels <= 1)
            {
                var outF = new float[pcm16.Length];
                for (int i = 0; i < pcm16.Length; i++) outF[i] = pcm16[i] / 32768f;
                return outF;
            }
            int frames = pcm16.Length / channels;
            var mono = new float[frames];
            int idx = 0;
            for (int f = 0; f < frames; f++)
            {
                int s = 0;
                for (int c = 0; c < channels; c++) s += pcm16[idx++];
                mono[f] = s / (channels * 32768f);
            }
            return mono;
        }
        private Task MarkUsedAsync(string id, float retentionBump = 0.0f)
     => _mem?.AdjustRetentionAsync(id, delta: retentionBump, usesDelta: 1, lastAccessMs: NowMs(), CancellationToken.None)
        ?? Task.CompletedTask;


        // Cheap local: call this when a seed or plan actually consumes a row
        private async Task CreditSeedAsync(string id, float intentFit, float surprBefore, float surprAfter)
        {
            // Reward fit + surprise reduction
            float gain = Math.Clamp((surprBefore - surprAfter), -1f, 1f);
            float bump = 0.05f * intentFit + 0.08f * Math.Max(0f, gain);
            await MarkUsedAsync(id, retentionBump: bump);
        }

        private async Task EnsureFlashbackSeedAsync(float[]? intentEmb, long now, CancellationToken ct)
        {
            if (now - _lastFlashSeedMs < 1200) return;
            _lastFlashSeedMs = now;
            // Gate by boredom or low surprise → crave older motifs
            if (_graph.Boredom < 0.45f && _thought.LastSurprise > 0.40f) return;

            // Pull older than 10 min, within last 24h
            var rows = await _mem.GetRangeAsync(
                modality: Modality.Audio, source: "cortex", sourceRef: "scene",
                startTsMs: now - 24 * 3600_000, endTsMs: now - 10 * 60_000, take: 256, ct: ct);

            if (rows.Count == 0) return;

            // --- intent strength ---
            bool weakIntent = (intentEmb == null || intentEmb.Length == 0);
            float[]? qj = weakIntent ? null : _joint.ToJoint(Modality.Audio, intentEmb!);

            // If we don’t have global favorites yet, build a quick, local fallback from these rows
            if (_flashFavIds.Count == 0)
            {
                try
                {
                    var localFavs = rows
                        .Where(m => !string.IsNullOrEmpty(m.Id))
                        .OrderByDescending(m => (m.Uses) + 2.0 * m.RetentionScore)
                        .Take(24)
                        .Select(m => m.Id!)
                        .ToList();
                    foreach (var id in localFavs) _flashFavIds.Add(id);
                }
                catch { /* non-fatal */ }
            }

            // Weights: rely less on sim when intent is weak, more on “likes”
            float wSim = weakIntent ? 0.35f : 0.70f;
            float wKeep = weakIntent ? 0.40f : 0.20f;
            float wPop = weakIntent ? 0.25f : 0.10f;

            var scored = rows.Select(m =>
            {
                if (!MemRows.TryAsAudioUnit(m, out var u, out var e) || e == null)
                    return (m, score: float.NegativeInfinity);

                float sim = 0f;
                if (qj != null)
                {
                    var ej = _joint.ToJoint(Modality.Audio, e);
                    sim = Cos(ej, qj);
                    if (!float.IsFinite(sim)) sim = 0f;
                    sim = MathF.Max(0f, sim);
                }

                var pop = (float)Math.Log10(1 + Math.Max(0, m.Uses));
                var keep = m.RetentionScore;

                // ⬇️ Long-term favorites get a tiny boost when intent is weak (or anytime, really).
                float fav = (!string.IsNullOrEmpty(m.Id) && _flashFavIds.Contains(m.Id)) ? 0.10f : 0f;

                float s = wSim * sim + wKeep * keep + wPop * pop + fav;
                return (m, score: s);
            })
            .Where(x => float.IsFinite(x.score))
            .OrderByDescending(x => x.score)
            .ToList();

            // Threshold: slightly higher when weak (to keep flashbacks crisp)
            float minScore = weakIntent ? 0.55f : 0.50f;

            var top = scored
                .Where(x => x.score >= minScore)
                .Take(2)
                .ToList();

            foreach (var x in top)
            {
                if (MemRows.TryAsAudioUnit(x.m, out var u, out var e) && e != null)
                {
                    _graph.SeedHistoricalAudioUnit(u, e, x.m.Id); 
                    await MarkUsedAsync(x.m.Id, retentionBump: 0.02f);
                }
            }
        }

        private void ReweightRetrievalFromReward(double r01)
        {
            // r01~[0..1], centered around 0.5
            double delta = (r01 - 0.5) * 0.08; // gentle
                                               // Push winners a bit, pull losers a bit
            if (_thought.LastSurprise < 0.4) _wRecency += delta; else _wNovel += delta;
            _wFlash += delta * 0.5;

            // Normalize and clamp
            double sum = Math.Max(1e-6, _wRecency + _wFlash + _wNovel);
            _wRecency = Math.Clamp(_wRecency / sum, 0.05, 0.85);
            _wFlash = Math.Clamp(_wFlash / sum, 0.05, 0.85);
            _wNovel = Math.Clamp(_wNovel / sum, 0.05, 0.85);
        }

        public void AttachStage(AvStage stage) => _stage = stage;
        private static long NowMs() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        public async Task Loop(CancellationToken ct)
        {
            await WarmStartInventoryAsync(NowMs(), ct);
            if (!_gate.IsReady) return;
            // 0) Hard preconditions for DI and staging
            if (_batchedMem is null)
                throw new InvalidOperationException("Cortex requires a non-null IBatchingMemoryStore");
            if (_mem is null)
                throw new InvalidOperationException("Cortex requires a non-null IMemoryStore");

            var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            bool hadInput = false;

            if (_stage != null && _stage.TryGetLatestAligned(out var aud, out var vid))
            {
                bool processed = false;
                // 1) AUDIO — guard against null/empty
                if (aud.Pcm16 != null && aud.Pcm16.Length > 0)
                {
                    _predict.OnAudio(ToMono(aud.Pcm16, 1), aud.SampleRate, aud.PtsMs);
                    var aiIsTalking1 = NowMs() < Interlocked.Read(ref _aiSpeakingUntilMs);

                    var units = AudioUnitizer.Segment(aud);

                    // Barge-in: if the user starts talking while we're speaking, drop the flag
                    if (aiIsTalking1)
                    {
                        var overlap = units.FirstOrDefault(u => u.Prosody.EnergyRms >= BargeInRms);
                        if (overlap != null && overlap.Pcm16?.Length > 0)
                        {
                            var embO = AudioEmbedV2.Compute(overlap.Pcm16, overlap.SampleRate);
                            var srcO = _graph.PredictSource(embO);
                            var overlapEnergy = overlap?.Prosody.EnergyRms ?? 0f;
                            _speakCts?.Cancel();
                            Interlocked.Exchange(ref _aiSpeakingUntilMs, 0);

                            ReinforceOverlap(srcO, weYielded: true, overlapEnergy);
                        }
                    }

                    foreach (var u in units)
                    {
                        var emb = AudioEmbedV2.Compute(u.Pcm16 ?? Array.Empty<short>(), u.SampleRate);

                        // Self vs. not self
                        var isSelfU = _lastSelfEmb != null && AudioUtils.Cosine(_lastSelfEmb, emb) >= 0.75f;

                        // Track last external voice unit for light “intent” biasing (kept from your prior design)
                        if (!isSelfU) _lastClientEmb = emb;

                        // For timing/UX heuristics: last user voice time (skip while we're talking)
                        if (!aiIsTalking1 && !isSelfU) _lastUserVoiceMs = u.TsEndMs;
                        // Voice VAD → mark recent client voice moment (debounced)
                        if (!isSelfU && u.Pcm16 is { Length: > 0 } && AudioDSP.HasVoice(u.Pcm16)
                            && (u.TsEndMs - System.Threading.Volatile.Read(ref _lastVoiceHitMs)) >= 200)
                        {
                            System.Threading.Interlocked.Exchange(ref _lastVoiceHitMs, u.TsEndMs);
                        }

                        // Persist some units with neutral sourceRef + carry row id into graph
                        var novelty = _graph.Novelty(emb);
                        var baseScore = MemRetention.ScoreAudioUnit("scene", u.Prosody, emb, novelty);
                        var score = ScalePersistenceScore(baseScore, u.Prosody, novelty, sourceRef: (isSelfU ? "scene:self" : "scene"));
                        bool persist = score >= 0.35f || Random.Shared.NextDouble() < 0.05;

                        var mem = MemRows.AudioUnit(u, emb, source: "cortex", sourceRef: (isSelfU ? "scene:self" : "scene"))
                                         .WithRetention(ApplyModalityBalance(score, MACKDEV.AI.Persistence.Modality.Audio, u.TsEndMs), MemoryFlags.UnitAudio);

                        if (persist)
                        {
                            await _batchedMem.EnqueueAsync(mem, ct);
                            RecordPersisted(MACKDEV.AI.Persistence.Modality.Audio, u.TsEndMs);

                        }

                        // Learn in-graph and pass id only if we actually persisted
                        _graph.ObserveAudioUnit(u, emb, persist ? mem.Id : null);
                    }
                    if (units.Count > 0) _sceneRms = units[^1].Prosody.EnergyRms;
                    processed = true;
                    // --- JOINT A/V OBSERVATION (after audio foreach, before video block) ---
                    if (vid.Jpeg != null && vid.Jpeg.Length > 0)
                    {
                        // with this (where you currently call OnVideo)
                        var vf = new MACKDEV.VideoFrame(vid.Jpeg, vid.Width, vid.Height, vid.PtsMs);
                        _predict.OnVideo(vf, vf.OffsetMs);
                        var lastAudio = units.Count > 0 ? units[^1] : null;
                        if (lastAudio != null && lastAudio.Pcm16 != null && lastAudio.Pcm16.Length > 0)
                        {
                            var aEmb = AudioEmbedV2.Compute(lastAudio.Pcm16, lastAudio.SampleRate);
                            var vEmb = VisionEmbedV2.Compute(vid.Jpeg, out _, out _, out _); // or keep VisionEmbed if you prefer 64-D

                            var ja = _joint.ToJoint(MACKDEV.AI.Persistence.Modality.Audio, aEmb);
                            var jv = _joint.ToJoint(MACKDEV.AI.Persistence.Modality.Image, vEmb);

                            var j = new float[_joint.JointDim];
                  
                            for (int i = 0; i < j.Length; i++) j[i] = 0.5f * (ja[i] + jv[i]);
                            _jointRing.Add(vid.PtsMs, j);
                            _graph.ObserveJoint(j, vid.PtsMs);

                            var m = new AIMemory
                            {
                                Modality = MACKDEV.AI.Persistence.Modality.Text,
                                Source = "cortex",
                                SourceRef = "joint:av",
                                TsStartMs = lastAudio.TsStartMs,
                                TsEndMs = vid.PtsMs,
                                Embed = j,
                                BlobKind = "joint/16d",
                                Text = "joint-av"
                            }.WithRetention(0.7f, MemoryFlags.Synthetic);

                            await _batchedMem.EnqueueAsync(m, ct);
                            RecordPersisted(MACKDEV.AI.Persistence.Modality.Text, vid.PtsMs);
                        }
                    }
                }

                // 2) VIDEO — strict null/length check (avoid ?.Length)
                if (now - _lastVisionEmbedMs >= 200 && vid.Jpeg != null && vid.Jpeg.Length > 0)
                {
                    // Base embed + ROI from VisionEmbedV2 (8x8 gray + 8-bin orient + ROI)
                    var emb = VisionEmbedV2.Compute(vid.Jpeg, out int w, out int h, out var roi);
                    var patch = new VisionPatch { TsMs = vid.PtsMs, Width = w, Height = h, Jpeg = vid.Jpeg, Embed = emb };

                    // Persist + learn full-frame patch (materialize row so we can edge-link)
                    var mImg = MemRows.ImagePatch(patch)
                        .WithRetention(ApplyModalityBalance(MemRetention.ScoreImagePatch(patch, emb),
                                                           MACKDEV.AI.Persistence.Modality.Image, patch.TsMs),
                                       MemoryFlags.UnitImage);
                    await _batchedMem.EnqueueAsync(mImg, ct);
                    RecordPersisted(MACKDEV.AI.Persistence.Modality.Image, patch.TsMs);
                    _graph.ObserveImagePatch(patch, emb);

                    // Graph: node + episode + audio co-occur
                    if (_edges != null)
                    {
                        await _edges.UpsertNodeAsync(mImg.Id, "mem", patch.TsMs, ct: ct);
                        if (InMemoryGraph.EpisodeIdProvider.TryGet(out var ep) && !string.IsNullOrEmpty(ep))
                        {
                            //await _edges.UpsertEdgeAsync(ep!, mImg.Id, "episode", 0.30f, patch.TsMs, 1, ct);
                            await _graph.ReinforceEdgeAsync(ep!, mImg.Id, "episode", 0.30f, patch.TsMs);
                        }
                            if (_graph.TryGetLatestAudioId(out var aid) && !string.IsNullOrEmpty(aid))
                        {
                            await _graph.ReinforceEdgeAsync(aid!, mImg.Id, "cooccur", 0.35f, patch.TsMs);
                            await _graph.ReinforceEdgeAsync(mImg.Id, aid!, "cooccur", 0.35f, patch.TsMs);
                            //await _edges.UpsertEdgeAsync(aid!, mImg.Id, "cooccur", 0.35f, patch.TsMs, 1, ct);
                            //await _edges.UpsertEdgeAsync(mImg.Id, aid!, "cooccur", 0.35f, patch.TsMs, 1, ct);
                        }
                    }
                    _lastVisionEmbedMs = now;

                    // ---------- ROI attention patch (robust) ----------
                    if (roi.Width > 0 && roi.Height > 0)
                    {
                        double areaFrac = (roi.Width * roi.Height) / Math.Max(1.0, (double)w * h);
                        bool shapeOk = roi.Width >= 12 && roi.Height >= 12
                                       && (double)roi.Width / roi.Height <= 4.0
                                       && (double)roi.Height / roi.Width <= 4.0;

                        if (areaFrac >= 0.05 && shapeOk)
                        {
                            try
                            {
                                var cropJpeg = ImageCropper.CropJpeg(vid.Jpeg, roi, clampToImage: true);
                                if (cropJpeg != null && cropJpeg.Length > 0)
                                {
                                    var embR = VisionEmbedV2.Compute(cropJpeg, out int rw, out int rh, out _);
                                    _graph.SetRoiEmbedding(embR, vid.PtsMs);

                                    bool allow = true;
                                    if (_lastRoiEmb != null && _lastRoiMs > 0)
                                    {
                                        var age = now - _lastRoiMs;
                                        var cos = Cos(_lastRoiEmb, embR);
                                        if (age < 1000 && cos >= 0.98f) allow = false;
                                    }

                                    if (allow)
                                    {
                                        var p2 = new VisionPatch { TsMs = vid.PtsMs, Width = rw, Height = rh, Jpeg = cropJpeg, Embed = embR };

                                        // Create ROI memory ONCE, then enqueue and use its Id.
                                        var mRoi = MemRows.ImagePatch(p2, source: "cortex", sourceRef: "image-roi")
                                                          .WithRetention(ApplyModalityBalance(MemRetention.ScoreImagePatch(p2, embR) + 0.10f,
                                                                                              MACKDEV.AI.Persistence.Modality.Image, p2.TsMs),
                                                                         MemoryFlags.UnitImage);

                                       await _batchedMem.EnqueueAsync(mRoi, ct);
                                        RecordPersisted(MACKDEV.AI.Persistence.Modality.Image, p2.TsMs);
                                        _graph.ObserveImagePatch(p2, embR);

     // Link once: node, episode, and audio↔ROI edges (joint + cooccur)
     if (_edges != null)
     {
         await _edges.UpsertNodeAsync(mRoi.Id, "mem", p2.TsMs, ct: ct);
                                            if (InMemoryGraph.EpisodeIdProvider.TryGet(out var ep2) && !string.IsNullOrEmpty(ep2))
                                            {
                                                await _graph.ReinforceEdgeAsync(ep2!, mRoi.Id, "episode", 0.32f, p2.TsMs);
                                                //await _edges.UpsertEdgeAsync(ep2!, mRoi.Id, "episode", 0.32f, p2.TsMs, 1, ct);
                                            }
         if (_graph.TryGetLatestAudioId(out var aid2) && !string.IsNullOrEmpty(aid2))
         {
             // strong directional "joint" tie from the latest audio unit → ROI
             //await _edges.UpsertEdgeAsync(aid2!, mRoi.Id, "joint", 0.55f, p2.TsMs, 1, ct);
            // // symmetric co-occurrence for graph walks
            // await _edges.UpsertEdgeAsync(aid2!, mRoi.Id, "cooccur", 0.38f, p2.TsMs, 1, ct);
             //await _edges.UpsertEdgeAsync(mRoi.Id, aid2!, "cooccur", 0.38f, p2.TsMs, 1, ct);

                                                await _graph.ReinforceEdgeAsync(aid2!, mRoi.Id, "joint", 0.55f, p2.TsMs);
                                                await _graph.ReinforceEdgeAsync(aid2!, mRoi.Id, "cooccur", 0.38f, p2.TsMs);
                                                await _graph.ReinforceEdgeAsync(mRoi.Id, aid2!, "cooccur", 0.38f, p2.TsMs);
                                            }
     }

                                        _lastRoiEmb = embR;
                                        _lastRoiMs = now;

                                        var roiJoint = _joint.ToJoint(MACKDEV.AI.Persistence.Modality.Image, embR);
                                        NormalizeInPlace(roiJoint);
                                        _jointRing.Add(p2.TsMs, roiJoint);
                                        _graph.SetRoiJoint(roiJoint, p2.TsMs);
                                        _graph.SetRoiRect(roi, w, h, p2.TsMs);

                                        // Affordances → tags
                                        var tags = AffordanceHub.RunAll(roi, w, h, embR);
                                        var tsVid = vid.PtsMs;
                                         foreach (var t in tags) _graph.ObserveAffordanceTag(tsVid, t);
                                         if (tags.Length > 0) _thought.ObserveAffordances(tsVid, tags);

                                        // Use frame PTS for causality; verify before learning to avoid same-tick self-confirmation
                                        if (tags.Length > 0)
                                        {
                                            _schema.ReportObservations(tsVid, tags);  // close out prior predictions first
                                            _schema.Observe(tsVid, tags);             // then learn this frame's tags
                                        }


                                        // Affordance graph edges (from ROI mem → concept)
                                        if (_edges != null && tags.Length > 0)
                                        {
                                            foreach (var tag in tags)
                                            {
                                                var conceptId = $"afford:{tag}";
                                                _ = _edges.UpsertNodeAsync(conceptId, "afford", p2.TsMs, usesDelta: 0);
                                                _ = _graph.ReinforceEdgeAsync(mRoi.Id, conceptId, "afford", 0.45f, p2.TsMs);
                                                //_ = _edges.UpsertEdgeAsync(mRoi.Id, conceptId, "afford", 0.45f, p2.TsMs, 1);
                                            }
                                        }
                                        // --- LITE SYMBOL GROUNDING (feature → abstract concept; soft links from recent audio) ---
                                        if (_edges != null && tags.Length > 0)
                                        {
                                            bool glyphish = tags.Contains("stroke_field") || tags.Contains("screen_text") || tags.Contains("tall_rigid");
                                            if (glyphish)
                                            {
                                                // Use a neutral, feature name (not "text")
                                                var conceptId = "concept:glyph_field";
                                                _ = _edges.UpsertNodeAsync(conceptId, "concept", p2.TsMs, usesDelta: 0);
                                                _ = _graph.ReinforceEdgeAsync(mRoi.Id, conceptId, "ground", 0.40f, p2.TsMs);
                                                //_ = _edges.UpsertEdgeAsync(mRoi.Id, conceptId, "ground", 0.40f, p2.TsMs, 1);

                                                // Connect a handful of recent audio ids with soft “describe/explain” edges
                                                int linked = 0;
                                                foreach (var audIdx in _graph.RecentAudioIds(p2.TsMs - 20_000, max: 6))
                                                {
                                                    _ = _graph.ReinforceEdgeAsync(audIdx, conceptId, "describe", 0.22f, p2.TsMs);
                                                    //_ = _edges.UpsertEdgeAsync(audIdx, conceptId, "describe", 0.22f, p2.TsMs, 1);
                                                    if (++linked >= 6) break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            catch { /* optional */ }
                        }
                    }
                    processed = true;
                }

                if (processed)
                    _graph.LinkTemporal(now);
                
                hadInput = processed;
                 // Update flowing thought pool from live joint stream
                _thought.Tick(now, _lastClientEmb, _sceneRms, ct);
            }
            if (!hadInput && _stage != null)
            {
                var (peekA, _) = _stage.PeekLatest();
                if (peekA is { Pcm16: { Length: > 0 } } a && a.PtsMs != _lastAudioPtsProcessed)
                {
                    _predict.OnAudio(ToMono(a.Pcm16, 1), a.SampleRate, a.PtsMs); // <--- add this
                    // AUDIO-ONLY fallback ingestion
                    var aiIsTalking2 = NowMs() < Interlocked.Read(ref _aiSpeakingUntilMs);

                    var units = AudioUnitizer.Segment(a);

                    // Barge-in: cancel speaking if the user cuts in
                    if (aiIsTalking2)
                    {
                        var overlap = units.FirstOrDefault(u => u.Prosody.EnergyRms >= BargeInRms);
                        if (overlap != null && overlap.Pcm16?.Length > 0)
                        {
                            var embO = AudioEmbedV2.Compute(overlap.Pcm16, overlap.SampleRate);
                            var srcO = _graph.PredictSource(embO);
                            ReinforceOverlap(srcO, weYielded: false, overlap.Prosody.EnergyRms);
                        }
                    }
                   
                    foreach (var u in units)
                    {
                        var emb = AudioEmbedV2.Compute(u.Pcm16 ?? Array.Empty<short>(), u.SampleRate);

                        // Self vs. not self
                        var isSelfU = _lastSelfEmb != null && AudioUtils.Cosine(_lastSelfEmb, emb) >= 0.75f;

                        // Track last external voice unit for light “intent” biasing (kept from your prior design)
                        if (!isSelfU) _lastClientEmb = emb;

                        // For timing/UX heuristics: last user voice time (skip while we're talking)
                        if (!aiIsTalking2 && !isSelfU) _lastUserVoiceMs = u.TsEndMs;

                        // Voice VAD → mark recent client voice moment (debounced)
                        if (!isSelfU && u.Pcm16 is { Length: > 0 } && AudioDSP.HasVoice(u.Pcm16)
                            && (u.TsEndMs - System.Threading.Volatile.Read(ref _lastVoiceHitMs)) >= 200)
                        {
                            System.Threading.Interlocked.Exchange(ref _lastVoiceHitMs, u.TsEndMs);
                        }

                        var novelty = _graph.Novelty(emb);
                        var baseScore = MemRetention.ScoreAudioUnit("scene", u.Prosody, emb, novelty);
                        var score = ScalePersistenceScore(baseScore, u.Prosody, novelty, sourceRef: (isSelfU ? "scene:self" : "scene"));
                        bool persist = score >= 0.35f || Random.Shared.NextDouble() < 0.05;

                         var mem = MemRows.AudioUnit(u, emb, source: "cortex", sourceRef: (isSelfU ? "scene:self" : "scene"))
                                         .WithRetention(ApplyModalityBalance(score, MACKDEV.AI.Persistence.Modality.Audio, u.TsEndMs),
                                                        MemoryFlags.UnitAudio);

                        if (persist)
                        {
                            await _batchedMem.EnqueueAsync(mem, ct);
                            RecordPersisted(MACKDEV.AI.Persistence.Modality.Audio, u.TsEndMs);
                        }

                        _graph.ObserveAudioUnit(u, emb, persist ? mem.Id : null);
                    }
                    if (units.Count > 0) _sceneRms = units[^1].Prosody.EnergyRms;

                    _graph.LinkTemporal(now);
                    _thought.Tick(now, _lastClientEmb, _sceneRms, ct);
                    _lastAudioPtsProcessed = a.PtsMs;
                    hadInput = units.Count > 0;
                }
            }
            // 3) Idle thinking
            if (!hadInput)
            {
                // --- IDLE: opportunistic seeding knobs (cheap, bounded) ---
                // weights ∈ [0..1] – keep them small-ish; your internal gates (min intervals) handle spam
                var yield = (float)_graph.YieldRateFor("awareness:client");   // 0..1
                var bored = _graph.Boredom;                                   // 0..1
                var curio = _thought.Curiosity01;                             // 0..1
                var surpr = _thought.LastSurprise;                            // 0..1

                // Intuition:
                // - Recency: stronger when curious and not yielding to client
                // - Novel (DB dip): stronger when bored (seek something new)
                // - Flashback: stronger when surprise is low (intent is weak) or boredom is high
                var wRecency = Math.Clamp(0.45f + 0.30f * curio - 0.25f * yield, 0.15f, 0.80f);
                var wNovel = Math.Clamp(0.20f + 0.45f * bored, 0.10f, 0.75f);
                var wFlash = Math.Clamp(0.12f + 0.30f * (1f - surpr) + 0.20f * bored, 0.10f, 0.70f);

                // Use the weights to modulate how often each seed fires this idle tick.
                if (Random.Shared.NextDouble() < wRecency)
                    await SeedHistoricalIfNeededAsync(_lastClientEmb, now, ct);

                if (Random.Shared.NextDouble() < wNovel)
                    _ = DbDipAsync(now, CancellationToken.None); // has its own internal min-gap

                if (Random.Shared.NextDouble() < wFlash)
                    await EnsureFlashbackSeedAsync(_lastClientEmb, now, CancellationToken.None);

                // --- (keep your existing idle thinking below) ----------------
                // Imagination: form a mental frame from ROI/intent/TopActive and observe it
                if (_imagery.TryStep(now, _lastClientEmb,
                     _graph.TryGetLatestRoi(out var roiEmb, out var _ts) ? roiEmb : null,
                     out var j))
                {
                    await _batchedMem.EnqueueAsync(MemRows.MentalFrame(j, "imagine", now), ct);
                }

                var thought = _graph.Think(now);
                if (thought != null)
                    await _batchedMem.EnqueueAsync(MemRows.Thought(thought, now), ct);

                if (thought != null)
                {
                    var tid = $"thought:{now}";
                    _ = _edges?.UpsertNodeAsync(tid, "thought", now);
                    await _batchedMem.EnqueueAsync(new AIMemory
                    {
                        Id = tid,
                        Modality = Modality.Text,
                        Source = "cortex",
                        SourceRef = "thought",
                        TsStartMs = now,
                        TsEndMs = now,
                        Text = thought,
                        BlobKind = "thought/text",
                        RetentionScore = 0.5f
                    }, ct);
                    await LinkThoughtToRecentAudioAsync(tid, now, ct);
                }



                _thought.Tick(now, _lastClientEmb, _sceneRms, ct);
            }
            _predict.Tick(now);

            // 4) Speaking policy with turn-taking (STREAMING VERSION)
            var aiIsTalking = NowMs() < Interlocked.Read(ref _aiSpeakingUntilMs);

            // detect dream mode (low external activity, enough inventory)
            var dreamMode = _graph.ShouldDream(now);

            if (!aiIsTalking)
            {
                // treat “no known user voice yet” as very quiet
                var sinceUser = (_lastUserVoiceMs > 0) ? (now - _lastUserVoiceMs) : long.MaxValue;

                // ambient quiet (consider EMA if you want extra stability)
                bool ambientQuiet = _sceneRms < 0.012f;

                // bored → shorter quiet threshold
                int quietThreshMs = (_graph.Boredom > 0.85f) ? 8000 : 15000;

                if (ambientQuiet && sinceUser > quietThreshMs)
                    dreamMode = true;
            }
            if (dreamMode)
                await BuildConceptMotifsIfDueAsync(now, ct);
            if (dreamMode) await PromoteHypothesesIfDueAsync(now, ct);
            // New: thought-driven speak trigger ("eyes open" reactions)
            float[]? thoughtIntent = null;
            bool thoughtSaysSpeak = _thought.ShouldSpeakNow(now, out thoughtIntent);

            if (!aiIsTalking && _warmSeedDone == 1 && (_graph.ShouldSpeak(now) || dreamMode || thoughtSaysSpeak))
            {
                _speakCts?.Cancel();
                _speakCts = new CancellationTokenSource();
                var speakCt = _speakCts.Token;

                // === NEW: build "intent" from last client-voice embedding (may be null) ===
                var intentEmb = thoughtIntent ?? _lastClientEmb; // bias by thought engine if available

                // (Optional) retrieve a few closest recent client units to bias continuity
                var recall = (intentEmb != null)
 ? await RetrieveContextAsync(intentEmb, sinceMs: now - 120_000, take: 8, CancellationToken.None)
 : new List<AIMemory>();
                // Boost image↔text pairs to surface multimodal context
                recall = PairBoost(recall);
                // Reward *recent* image memories lightly if they exist (best-effort salience shaping)
                try
                {
                    var recentImgs = await _mem.RecentAsync(Modality.Image, "cortex", "scene", sinceTsMs: now - 5000, take: 4, CancellationToken.None);
                    foreach (var im in recentImgs)
                    {
                        if (!string.IsNullOrEmpty(im?.Id))
                            RoiPicker.FeedbackForMemory(im.Id, reward: 0.3f, tsMs: now);
                    }
                }
                catch { /* non-fatal */ }

                // === Adaptive knobs ===
                var yieldRate = _graph.YieldRateFor("awareness:client");  // 0..1
                                                                          // Fewer chunks when we often must yield; more when the world is quiet.
                                                                          // Predictor spam control by learning-progress gating
                var lp = _graph.LearningProgress01; // 0..1
                // (no SetPredictorBudget in ThoughtEngine; gating left to internal heuristics)

                                int maxChunks = dreamMode
                ? (yieldRate < 0.25 ? 200 : (yieldRate < 0.5 ? 120 : 60))
                : 40;
                // Curiosity → a touch longer utterances
                var curiosity = _thought.Curiosity01; // 0..1

                // Softer volume in dream mode
                float outGainBase = dreamMode ? 0.35f : 1.0f;

                _ = Task.Run(async () =>
                {
                    try
                    {
                        const int sr = 16000;
                        int chunks = 0;

                        while (!speakCt.IsCancellationRequested && chunks < maxChunks)
                        {
                            // Soft shorten when ambient is loud (no stopping)
                            var pressure = Math.Clamp((_sceneRms - 0.02f) * 5.0f, 0f, 1f);

                            var baseMs = dreamMode ? 100 : 120;
                            var spanMs = dreamMode ? 100 : 60;
                            var desiredMs = baseMs + (int)Math.Round((1.0 - yieldRate) * spanMs);

                            bool voiceSoon = await LikelyVoiceSoonAsync(now);
                            bool askMode = !voiceSoon && _thought.LastSurprise > 0.55f;
                            if (askMode) desiredMs = Math.Clamp(desiredMs, 80, 120);

                            // Curiosity lengthens a touch
                            desiredMs = (int)Math.Round(desiredMs * (1.0 + 0.25 * curiosity));

                            // Smooth pacing: blend with an EMA to avoid jittery chunk lengths
                            _tempoEmaMs = 0.85 * _tempoEmaMs + 0.15 * desiredMs;
                            desiredMs = (int)Math.Round(0.5 * desiredMs + 0.5 * _tempoEmaMs);

                            // track surprise to measure effect of this chunk
                            float surprBefore = _thought.LastSurprise;

                            // ---- seed memory just-in-time for the planner ----
                            var loopNow = NowMs();
                            await SeedHistoricalIfNeededAsync(intentEmb, loopNow, CancellationToken.None);
                            //await EnsureFlashbackSeedAsync(intentEmb, loopNow, CancellationToken.None);

                         
                            // (we already computed desiredMs above; modulate final ms by drives & surprise)
                            float drive = _graph.Boredom;           // 0..1
                            float surpr = _thought.LastSurprise;    // 0..1
                            int ms = (int)Math.Clamp(desiredMs * (0.8f + 0.6f * drive - 0.4f * surpr), 220, 1600);

                            // If intent is weak and curiosity is high, bias toward speaking a hypothesis
                            bool weakIntent = (intentEmb == null || intentEmb.Length == 0);
                            bool hype = weakIntent && (_thought.Curiosity01 > 0.60f) && (Random.Shared.NextDouble() < 0.25);
                            bool preferConcepts = true || hype; // keep concept-nudge on, hype increases effect via scoring above
                            float hypFavor = hype ? 0.06f : 0.0f; // small additive bump; combines with concept nudges

                            // tiny bias to reuse favorites when intent is weak
                            float[]? intent = intentEmb; // (already set above)
                            await EnsureFlashbackSeedAsync(intent, loopNow, CancellationToken.None);

                            var plan = Speaking.PlanFromInventory(
                                _graph, _joint,
                                desiredMs: ms,
                                intent: intentEmb,
                                preferConcepts: preferConcepts,
                                flashFavBoost: ((surpr < 0.25f) ? 0.10f : 0.0f) + hypFavor
                            );

                            // Collect IDs for units used in this plan
                            var usedIds = new List<string>(plan.Units.Count);
                            foreach (var au in plan.Units)
                                if (_graph.TryGetUnitId(au.TsStartMs, au.TsEndMs, out var id) && !string.IsNullOrEmpty(id))
                                    usedIds.Add(id);

                            // Keep your existing bump
                            if (usedIds.Count > 0)
                                await _mem.BumpUsageAsync(usedIds, NowMs(), retentionBoost: 0.03f, pinIfPopular: true);

                            // Keep recently used memories “hot” in the working activation
                            var nowMs = NowMs();
                            foreach (var id in usedIds)
                                _graph.BoostActivation(id, delta: 0.35f, nowMs);  // 0.35 is enough to be felt


                            // mark as recently used for skip-on-next-pick
                            //  if (usedIds.Count > 0)
                            //      SpeakingHelper.MarkUsed(usedIds);

                            Speaking.MarkRecentlyUsed(usedIds);

                            var pcm16 = Speaking.Render(plan, sr) ?? Array.Empty<short>();
                            if (pcm16.Length == 0) break;

                            // Gentle ducking under ambient pressure; never mute
                            var duck = 1.0f - 0.5f * pressure; // 1.0..0.5
                            bool rmsUp = await RmsLikelyUpAsync(_mem, now);
                            if (rmsUp) outGainBase *= 0.85f; // gentle pre-duck

                            ApplyGainInPlace(pcm16, outGainBase * duck);

                            var durMs = (int)Math.Round(1000.0 * pcm16.Length / sr);
                            Interlocked.Exchange(ref _aiSpeakingUntilMs, NowMs() + durMs + 80);

                            await _batchedMem.EnqueueAsync(MemRows.Utterance(pcm16, sr, NowMs(), $"units={plan.Units.Count};ms={durMs};duck={duck:F2}"), CancellationToken.None);

                            OnSpeak?.Invoke(pcm16, sr);






                            // Mimicry self-reward: compare spoken prosody to the latest heard prosody
                        if (ProsodyCache.TryGet(out var hp))
                        {
                            MimicryLite.EvaluateAndReward(
                                pcm16, sr, hp,
                                (tag, val) => { /* OPTIONAL: telemetry hook */ }
                            );
                        }
                            _graph.MarkSpoke(NowMs());
                            chunks++;
                            // --- Learning-driven nudges + credit per used id ---
                            float surprAfter = _thought.LastSurprise;

                            // Nudge the idle weights only if we actually used some memories this chunk
                            if (usedIds.Count > 0)
                            {
                                float gain = MathF.Max(0f, surprBefore - surprAfter);

                                // Intrinsic curiosity: higher error => explore more
                                float curious = Curiosity01();     // 0..1
                                
                                                                // Keep same baselines, add curiosity coupling
                                                                // - When we "understand" (surprise drops) AND we're curious, push novelty harder
                                                                // - Recency gets a smaller positive nudge (grounding in recent context)
                                                                // - Flash gets its regular reward tie-in
                                _wFlash = Math.Clamp(_wFlash + 0.05f * gain, 0.05f, 0.85f);
                                _wRecency = Math.Clamp(_wRecency + 0.02f * gain + 0.01f * curious, 0.10f, 0.85f);
                                _wNovel = Math.Clamp(_wNovel - 0.03f * gain + 0.06f * curious, 0.05f, 0.85f);

                                // Credit each used id (intent-fit: mild if no explicit intent)
                                float intentFit = (intentEmb != null && intentEmb.Length > 0) ? 0.75f : 0.40f;
                                foreach (var uid in usedIds)
                                    await CreditSeedAsync(uid, intentFit, surprBefore, surprAfter);

                                // Optional: if a used id is a concept, keep its centroid fresh
                             
                                foreach (var uid in usedIds)
                                {
                                    if (uid.StartsWith("concept:", StringComparison.OrdinalIgnoreCase))
                                    {
                                        if (_graph.TryGetAudioEmbedding(uid, out var e, out var _, out var _))
                                            _graph.UpdateConceptCentroid(uid, Modality.Audio, e!, nowMs, alpha: 0.12f);
                                        // If you carry joint/text embeddings, update joint too
                                        //_graph.UpdateConceptCentroid(uid, Modality.Text, jointEmb, nowMs, 0.12f);
                                    }
                                }
                            }

                            var tailRms = plan.Units.Count > 0 ? plan.Units[^1].Prosody.EnergyRms : 0f;
                            int tailPause = tailRms < 0.012f ? 40 : 0;  // ~40ms feels snappy but natural

                            // Existing pause:
                            int basePause = dreamMode ? 30 : 20;
                            int extraPause = (int)Math.Round(40 * pressure);

                            // Replace your existing Task.Delay(...) with:
                            await Task.Delay(basePause + extraPause + tailPause, speakCt);
                        }
                    }
                    catch (OperationCanceledException) { /* normal */ }
                    catch (Exception ex)
                    {
                        try
                        {
                            await _batchedMem.EnqueueAsync(
                                MemRows.Thought($"speak-loop-crash: {ex.GetType().Name} {ex.Message}", NowMs()),
                                CancellationToken.None);
                        }
                        catch { /* avoid recursive failures */ }
                    }
                });
            }
          

            // 5) Recluster + centroid persistence (defensive)
            try
            {
                if (_graph.ReclusterIfDue(now, out var updates))
                {
                    foreach (var (centroid, label) in updates)
                    {
                        var mCent = MemRows.Centroid(centroid, label, now);
                        await _batchedMem.EnqueueAsync(mCent, ct);

                        // Graph edges: recent members → centroid
                        if (_edges != null)
                        {
                            var since = now - 10 * 60_000; // last 10 minutes
                            int linked = 0;
                            foreach (var memberId in _graph.RecentAudioIds(since, max: 512))
                            {
                                _ = _graph.ReinforceEdgeAsync(memberId, mCent.Id, "centroid", 0.35f, now);
                                //_ = _edges.UpsertEdgeAsync(memberId, mCent.Id, "centroid", 0.35f, now, 1);
                                if (++linked >= 512) break;
                            }
                            _ = _edges.UpsertNodeAsync(mCent.Id, "centroid", now, usesDelta: 0);
                        }
                    }
                }
            }
            catch { /* keep loop resilient */ }

            if (!aiIsTalking && (dreamMode || _graph.Boredom > 0.7f) && _act != null)
            {
                var (ok, outcome) = await _act.SendAsync("ping", new { where = "environment" }, ct);
                var toolRow = MemRows.ToolUse(
                verb: "ping", ok: ok, tsMs: now,
                payload: new { where = "environment" }, outcome: outcome, toolId: "actuator"
                                );
                await _batchedMem.EnqueueAsync(toolRow.WithRetention(toolRow.RetentionScore, MemoryFlags.Synthetic), ct);
                ReinforceActuation(ok, outcome, now);
            }

        }
        private static List<float[]> WeightedKMeansCosine(List<(float[] emb, float w)> pts, int k)
        {
            // dumb but effective: pick k seeds by top weights, then 3 mean steps
            k = Math.Clamp(k, 1, Math.Min(8, pts.Count));
            var cent = pts.OrderByDescending(p => p.w).Take(k).Select(p => (float[])p.emb.Clone()).ToList();
            for (int it = 0; it < 3; it++)
            {
                var buckets = Enumerable.Range(0, cent.Count).Select(_ => new List<(float[] e, float w)>()).ToList();
                foreach (var (e, w) in pts)
                {
                    int bi = 0; double bd = double.MaxValue;
                    for (int i = 0; i < cent.Count; i++)
                    {
                        var d = 1.0 - Cos(e, cent[i]);
                        if (d < bd) { bd = d; bi = i; }
                    }
                    buckets[bi].Add((e, Math.Max(1e-6f, w)));
                }
                for (int i = 0; i < cent.Count; i++)
                {
                    var b = buckets[i]; if (b.Count == 0) continue;
                    var m = new float[cent[i].Length];
                    float ws = 0;
                    foreach (var (e, w) in b) { ws += w; for (int d = 0; d < m.Length; d++) m[d] += e[d] * w; }
                    for (int d = 0; d < m.Length; d++) m[d] /= ws;
                    cent[i] = m;
                }
            }
            return cent;
        }
        private long _lastConceptBuildMs = 0;
        private async Task BuildConceptMotifsIfDueAsync(long now, CancellationToken ct)
        {
            if (now - _lastConceptBuildMs < 60_000) return;
            _lastConceptBuildMs = now;

            // pull recent-but-not-too-recent high-value audio rows
            var rows = await _mem.GetRangeAsync(Modality.Audio, "cortex", "scene",
                startTsMs: now - 6 * 3600_000, endTsMs: now - 30_000, take: 512, ct: ct);

            var pts = new List<(string id, float[] emb, float score)>();
            foreach (var r in rows)
                if (MemRows.TryAsAudioUnit(r, out var u, out var e) && e != null)
                {
                    var score = 0.6f * r.RetentionScore + 0.4f * (float)Math.Log10(1 + Math.Max(0, r.Uses));
                    if (score > 0.25f) pts.Add((r.Id, e, score));
                }
            if (pts.Count < 12) return;

            // weighted K-means lite: seed K by top scores
            int K = Math.Clamp(pts.Count / 24, 2, 8);
            var centroids = WeightedKMeansCosine(pts.Select(p => (p.emb, p.score)).ToList(), K);

            int idx = 0;
            foreach (var c in centroids)
            {
                var cid = $"concept:{now}:{idx++}";
                _ = _edges?.UpsertNodeAsync(cid, "concept", now);
                var mCent = MemRows.Centroid(c, $"concept:audio", now);
                mCent.Id = cid;
                await _batchedMem.EnqueueAsync(mCent, ct);

                // link members to concept
                foreach (var p in pts.OrderByDescending(p => Cos(p.emb, c)).Take(32))
                    await _graph.ReinforceEdgeAsync(cid, p.id, "member", signal: Cos(p.emb, c), nowMs: now);
            }
        }
         private long _lastHypoMs = 0;
        private async Task PromoteHypothesesIfDueAsync(long now, CancellationToken ct)
        {
            // Cooldown + only when there's curiosity or boredom to fuel imagination
            if (now - _lastHypoMs < 4_000) return;
            var curiosity = _thought.Curiosity01; // 0..1
            if (curiosity < 0.35f && _graph.Boredom < 0.60f) return;
            _lastHypoMs = now;

            // Pull a small ring of recent joint states (mind snapshots)
            var ring = _graph.ExportJointRing(keep: 16);
            if (ring == null || ring.Count < 6) return;

            // Weigh by recency (EMA-ish) so clusters reflect the "current feel"
            var pts = new List<(float[] emb, float w)>();
            for (int i = 0; i < ring.Count; i++)
            {
                var (t, v) = (ring[i].ts, ring[i].v);
                if (v == null) continue;
                float age = Math.Clamp((now - t) / 3000f, 0f, 4f);
                float w = MathF.Exp(-age); // 1.0, 0.7, 0.49, ...
                pts.Add((v, w));
            }
            if (pts.Count < 6) return;

            // Cluster joint states into 1..3 centroids depending on affordance richness
            var freshAff = _graph.GetRecentAffordanceKeys(now, windowMs: 1500);
            int K = Math.Clamp(freshAff.Count > 0 ? 2 : 1, 1, 3);
            var cents = WeightedKMeansCosine(pts, K);

            // Choose an affordance "cue" if any; fall back to latent label
            string cue = freshAff.Count > 0 ? freshAff.First() : "latent";

            // Build 1–3 hypotheses
            foreach (var c in cents)
            {
                // Short hash for stability without collisions
                int h = 0; for (int i = 0; i < Math.Min(12, c.Length); i++) h = (h * 131) ^ BitConverter.SingleToInt32Bits(c[i]);
                string conceptId = $"concept:hypo:{cue}:{(h & 0xFFFF):x4}";

                // Evidence: grab a few very recent audio ids and tie them as evidence
                var evidence = _graph.RecentAudioIds(now - 3000, max: 4).ToList();
                var hyp = MemRows.Hypothesis(conceptId, confidence01: 0.40f + 0.20f * curiosity, tsMs: now,
                                             evidenceIds: evidence.ToArray(),
                                             spec: new { cue, centsz = c.Length });
                await _mem.SaveAsync(hyp, ct);

                // Link evidence edges (one-way from hypothesis → evidence)
                if (_edges != null)
                {
                    foreach (var e in evidence)
                        await _edges.UpsertEdgeAsync(hyp.Id, e, "evidence", w: 0.30f, ts: now);
                }

                // Seed the concept centroid (joint) so the mind can navigate to it
                _graph.UpdateConceptCentroid(conceptId, Modality.Text, c, nowMs: now, alpha: 0.25f);

                // Publish a tiny "test" — ask the actuator to scan or probe
                if (_act != null)
                {
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            var (ok, outcome) = await _act.SendAsync("scan", new { concept = conceptId, cue }, ct);
                            if (ok)
                            {
                                await _mem.AdjustRetentionAsync(conceptId, delta: 0.08f, usesDelta: 1, lastAccessMs: now, ct);
                                _graph.UpdateConceptCentroid(conceptId, Modality.Text, c, nowMs: now, alpha: 0.15f);
                            }
                        } catch {}
                    }, ct);
                }
            }
        }
        private async Task LinkThoughtToRecentAudioAsync(string thoughtId, long now, CancellationToken ct)
        {
            // look back ~6s for recent audio ids
            foreach (var aid in _graph.RecentAudioIds(now - 6000, max: 12))
            {
                // strength by temporal proximity
                float d = Math.Clamp((now - _graph.GetAudioEndMs(aid)) / 6000f, 0f, 1f);
                float signal = 1f - d; // nearer = stronger
                await _graph.ReinforceEdgeAsync(thoughtId, aid, "cooccur", signal, now);
                await _graph.ReinforceEdgeAsync(aid, thoughtId, "cooccur", signal, now);
            }
        }

        // === Pair-aware booster (reflection-based; compile-safe) ===
        private static List<AIMemory> PairBoost(List<AIMemory> items)
        {
            if (items == null || items.Count == 0) return items;
            var t = typeof(AIMemory);
            var idP = t.GetProperty("Id");
            var parentP = t.GetProperty("ParentId");
            var modP = t.GetProperty("Modality");
            if (idP == null) return items;
            string GetId(object o) => idP.GetValue(o) as string ?? "";
            string GetMod(object o) => modP == null ? "" : modP.GetValue(o)?.ToString() ?? "";
            string GetParent(object o) => parentP == null ? "" : parentP.GetValue(o) as string ?? "";

            var map = items.ToDictionary(i => GetId(i), i => i);
            var score = items.ToDictionary(i => GetId(i), _ => 0f);

            foreach (var i in items)
            {
                var id = GetId(i);
                var mod = GetMod(i);
                var pid = GetParent(i);
                if (!string.IsNullOrEmpty(pid) && map.ContainsKey(pid))
                {
                    // Text child + Image parent or vice versa ⇒ small mutual boost
                    score[id] += 0.15f;
                    score[pid] = score.TryGetValue(pid, out var s) ? s + 0.15f : 0.15f;
                }
            }
            // Stable sort by boost
            return items.OrderByDescending(i => score[GetId(i)]).ToList();
        }
         private async Task DbDipAsync(long now, CancellationToken ct)
        {
            if (now - _lastDbDipMs < MinDipIntervalMs) return;
            _lastDbDipMs = now;

            var anchors = new List<(Modality mod, float[] emb, long t0, long t1)>();

            if (_graph.TryGetLatestRoi(out var roiEmb, out var ts))
                anchors.Add((Modality.Image, roiEmb, ts - 400, ts));

            if (_graph.TryGetLatestAudioId(out var audId) && 
                _graph.TryGetAudioEmbedding(audId, out var audEmb, out var t0, out var t1))
                anchors.Add((Modality.Audio, audEmb, t0, t1));

            if (anchors.Count == 0) return;

            // oscillate a bit to create bursts of exploration
            int budget = DipBudgetPerTick + (_osc.Value01(now) > 0.72f ? 2 : 0)
           + (int)Math.Round(2 * _thought.Curiosity01);

            foreach (var (mod, emb, t0a, t1a) in anchors)
            {
                if (budget <= 0) break;
                var since = now - 60_000; // favor recent
                var nearest = await _mem.GetNearestByEmbeddingAsync(emb, mod,
                    topK: Math.Min(8, budget), sinceMs: since, minCosine: MinDipSim, ct);

                foreach (var m in nearest)
                {
                    if (budget-- <= 0) break;
                    if (mod == Modality.Image && m.Embed != null)
                        _graph.SeedHistoricalImagePatch(new VisionPatch { TsMs = m.TsEndMs }, m.Embed);
                    if (mod == Modality.Audio && m.Embed != null)
                        _graph.SeedHistoricalAudioUnit(new AudioUnit { TsStartMs = m.TsStartMs, TsEndMs = m.TsEndMs }, m.Embed, id: m.Id);

                    if (EpisodeIdProvider.TryGet(out var ep) && _edges != null)
                    {
                        await _graph.ReinforceEdgeAsync(ep!, m.Id, "episode", 0.25f, now);
                        //await _edges.UpsertEdgeAsync(ep!, m.Id, "episode", w: 0.25f, ts: now, countDelta: 0);
                    }
                }
            }
        }
        public async Task WarmStartInventoryAsync(long now, CancellationToken ct)
        {
            // one-shot guard
            if (Interlocked.Exchange(ref _warmSeedDone, 1) != 1)
            {

                // Pull a decent slab (24h), avoid the very latest minute to dodge echo
                long end = now - 60_000;
                long start = end - 24 * 60 * 60 * 1000;

                // Pull a wide slice; we'll rank client-side
                var rows = await _mem.GetRangeAsync(
                    modality: MACKDEV.AI.Persistence.Modality.Audio,
                    source: "cortex",
                    sourceRef: "scene",
                    startTsMs: start,
                    endTsMs: end,
                    take: 2048,
                    ct: ct);

                if (rows.Count != 0)
                {
                    try
                    {
                        // Persisted favorites: high-usage & high-retention items
                        var favs = rows
                            .Where(m => m.Uses >= 8 && m.RetentionScore >= 0.60f && !string.IsNullOrEmpty(m.Id))
                            .OrderByDescending(m => m.Uses + 2.0 * m.RetentionScore)
                            .Take(24)
                            .Select(m => m.Id!)
                            .ToList();
                        _flashFavIds = new HashSet<string>(favs, StringComparer.OrdinalIgnoreCase);
                        _graph.SetFlashFavorites(_flashFavIds);
                    }
                    catch { /* non-fatal */ }
                    // Score: retention + light recency + usage; then subsample for diversity across time
                    static float TimeSpread(long t, long nowMs)
                    {
                        // prefer 5min..12h old, suppress very-fresh and very-old
                        double ageMin = Math.Clamp((nowMs - t) / 300000.0, 0.0, 1.0); // 0..1 by 5min
                        double ageDay = Math.Clamp(1.0 - (nowMs - t) / (24.0 * 3600_000.0), 0.0, 1.0);
                        return (float)(0.6 * ageMin + 0.4 * ageDay);
                    }

                    var scored = new List<(AIMemory m, AudioUnit u, float[] emb, float s)>(rows.Count);
                    foreach (var m in rows)
                    {
                        if (!MemRows.TryAsAudioUnit(m, out var u, out var emb) || emb == null || (u.Pcm16?.Length ?? 0) == 0) continue;
                        // skip our own utterances if any slipped in
                        if (string.Equals(m.SourceRef, "utterance", StringComparison.OrdinalIgnoreCase)) continue;

                        float s = 0.55f * m.RetentionScore
                                  + 0.25f * (float)Math.Log10(1 + Math.Max(0, m.Uses))
                                  + 0.20f * TimeSpread(m.TsEndMs, end);
                        scored.Add((m, u, emb!, s));
                    }

                    // Take top 512, but enforce rough time diversity (bucket by 10min)
                    var byBucket = scored
                        .OrderByDescending(x => x.s)
                        .GroupBy(x => (x.m.TsEndMs / 600_000)) // 10min bucket
                        .SelectMany(g => g.Take(6))             // up to 6 per bucket
                        .Take(512)
                        .ToList();

                    foreach (var x in byBucket)
                        _graph.SeedHistoricalAudioUnit(x.u, x.emb, x.m.Id);
                }
            }

            _ = Task.Run(async () =>
            {
                var ok = await ActiveMindSnapshotV2.TryRestoreAsync(_graph, _thought, _reward, _osc, ActiveMindSnapshotV2.DefaultPath, NowMs());
                if (ok) _restoredActive = 1;
            });



        }
        private async Task SeedHistoricalIfNeededAsync(float[]? intentEmb, long now, CancellationToken ct)
        {
            var yieldRate = (float)_graph.YieldRateFor("awareness:client");  // 0..1
            var curiosity = _thought.Curiosity01;                            // 0..1
                                                                             // When curious and not yielding much, seed more often; when yielding a lot, chill.
            int baseMs = 1100;
            int faster = (int)Math.Round(500 * curiosity * (1.0 - yieldRate));
            int slower = (int)Math.Round(500 * yieldRate);
            int gateMs = Math.Max(500, baseMs - faster + slower);

            if (now - _lastHistSeedMs < gateMs) return;
            _lastHistSeedMs = now;

            // Look back a few hours, but avoid the last minute so we don’t re-pull very recent stuff.
            long end = now - 60_000;
            long start = end - 4 * 60 * 60 * 1000; // 4h

            // Pull a moderate slab; we’ll rank client-side.
            var rows = await _mem.GetRangeAsync(
                modality: MACKDEV.AI.Persistence.Modality.Audio,
                source: "cortex",
                sourceRef: "scene",
                startTsMs: start,
                endTsMs: end,
                take: 256,
                ct: ct);

            if (rows.Count == 0) return;

            // If we have an intent (last client unit), use it; else fall back to 60s joint mean.
            float[]? q = intentEmb;
            if (q == null && TryGetJointMeanSince(now - 60_000, out var jMean) && jMean.Length > 0)
            {
                // project joint mean back into "audio intent" by using audio joint projection as is
                // (PlanFromInventory will still do its own matching; this only improves our ranking here)
             //   q = _joint.FromJointToAudio(jMean); // if you don’t have this, just skip and let scores use retention
            }

            // Score rows: similarity (if q), retention, age preference for “not just recent”
            List<(AIMemory row, float score)> scored = new(rows.Count);
            foreach (var m in rows)
            {
                if (!MemRows.TryAsAudioUnit(m, out _, out var emb) || emb == null) continue;

                float sim = 0f;
                if (q != null && q.Length == emb.Length)
                {
                    sim = Cos(q, emb); // your Cortex.Cos(float[],float[])
                    if (float.IsNaN(sim) || float.IsInfinity(sim)) sim = 0f;
                    sim = MathF.Max(0f, sim);
                }

                // Age: prefer > 5min old (de-bias from "just heard")
                float ageMin = (float)Math.Clamp((end - m.TsEndMs) / 300_000.0, 0.0, 1.0); // 0..1 by 5min
                float keep = m.RetentionScore;

                // Final: heavier weight on sim if present, but always let retention contribute
                float uses = (float)Math.Log10(1 + Math.Max(0, m.Uses));
                float s = 0.55f * sim + 0.25f * keep + 0.10f * ageMin + 0.10f * uses;
                scored.Add((m, s));
            }

            if (scored.Count == 0) return;

            // Take top N (small), with a bit of diversity
            var top = scored.OrderByDescending(x => x.score)
                            .Take(24)
                            .ToList();

            // Seed into graph (don’t tick drives)
            foreach (var t in top)
            {
                if (MemRows.TryAsAudioUnit(t.row, out var u, out var emb) && emb != null && u.Pcm16 != null)
                    _graph.SeedHistoricalAudioUnit(u, emb, t.row.Id);
            }
         
        }
        private async Task<bool> LikelyVoiceSoonAsync(long nowMs)
        {
            var lastHit = System.Threading.Volatile.Read(ref _lastVoiceHitMs);
            if (lastHit > 0 && (nowMs - lastHit) <= 600) return true;

            var preds = await _mem.GetRangeAsync(
                modality: Modality.Text,
                source: "predictor",
                sourceRef: "scene.voiceNext600ms",
                startTsMs: nowMs - 1200, endTsMs: nowMs + 600, take: 8);
            return preds.Any(p => p.RetentionScore >= 0.70f);
        }
        private static async Task<bool> RmsLikelyUpAsync(IMemoryStore mem, long nowMs)
        {
            // Look at recent "rmsDelta" predictions due ~now (+/- 0.8s window)
            var preds = await mem.GetRangeAsync(
                modality: MACKDEV.AI.Persistence.Modality.Text,
                source: "predictor",
                sourceRef: "scene.rmsDelta800ms",
                startTsMs: nowMs - 2000,  // a bit of history
                endTsMs: nowMs + 800,     // within horizon
                take: 12);

            foreach (var p in preds)
            {
                // Confidence lives in RetentionScore: 0.35..1.0 (0.35 + 0.5 * conf)
                // Use a modest threshold so only strong signals apply.
                if (p.RetentionScore < 0.65f) continue;

                // The PredictionService stored { kind, baseRms, slope, sign } into MetaJson
                // We just need sign > 0 for "rms likely up".
                if (string.IsNullOrWhiteSpace(p.MetaJson)) continue;

                try
                {
                    using var doc = System.Text.Json.JsonDocument.Parse(p.MetaJson);
                    if (doc.RootElement.TryGetProperty("sign", out var signEl))
                    {
                        var sign = signEl.GetInt32();
                        if (sign > 0) return true;
                    }
                }
                catch { /* ignore malformed */ }
            }
            return false;
        }
        public void ObserveExternalAudioUnit(AudioUnit u, float[] emb, string sourceRef)
        {
            _graph.LearnSource(emb, sourceRef);
            _graph.ObserveAudioUnit(u, emb);
        }
        private static float Cos(float[] a, float[] b)
        {
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            return (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb) + 1e-9));
        }
         // Curiosity ~ how wrong we are about the near future of our joint state.
        // Uses the last three joint vectors (exported by the graph) with a simple momentum predictor.
        private float Curiosity01()
        {
            try
            {
                // We only need a few most recent joint states
                var ring = _graph.ExportJointRing(keep: 3);
                if (ring == null || ring.Count< 3) return 0.0f;

                var prevPrev = ring[^3].v;
                var prev = ring[^2].v;
                var actual = ring[^1].v;
                if (prev == null || prevPrev == null || actual == null) return 0.0f;

                // Simple momentum: z_hat = prev + 0.5 * (prev - prevPrev)
                var zhat = new float[prev.Length];
                for (int i = 0; i<prev.Length; i++)
                {
                    float vel = prev[i] - prevPrev[i];
                    zhat[i] = prev[i] + 0.5f * vel;
                }
                var c = 1f - MathF.Max(-1f, MathF.Min(1f, Cos(zhat, actual)));
                return Math.Clamp(c, 0f, 1f);
            }
            catch { return 0.0f; }
        }
        private async Task<List<AIMemory>> RetrieveContextAsync(float[] queryEmb, long sinceMs, int take, CancellationToken ct)
        {
            var now = NowMs();
            var recent = await _mem.RecentAsync(Modality.Audio, "cortex", "scene", sinceMs, 256, ct);
            var qj = _joint.ToJoint(Modality.Audio, queryEmb);

            List<(AIMemory mem, float score)> rank(List<AIMemory> pool)
                => pool.Where(r => r.Embed != null)
                       .Select(r => {
                           var j = _joint.ToJoint(Modality.Audio, r.Embed!);
                           var c = Cos(qj, j);
                           var usesBoost = (float)Math.Log10(1 + Math.Max(0, r.Uses)); // tiny bias for “liked”
                           var score = 0.90f * c + 0.10f * usesBoost;
                           return (mem: r, score);
                       })
                       .OrderByDescending(x => x.score)
                       .ToList();

            var scored = rank(recent);

            // If we didn’t get enough, widen to a longer horizon (older favorites can join)
            if (scored.Count < take / 2)
            {
                var older = await _mem.GetRangeAsync(
                    modality: Modality.Audio, source: "cortex", sourceRef: "scene",
                    startTsMs: now - 24 * 3600_000, endTsMs: now - 10 * 60_000, take: 512, ct: ct);

                var scoredOlder = rank(older);
                // merge distinct by Id
                var have = new HashSet<string>(scored.Select(s => s.mem.Id));
                foreach (var s in scoredOlder)
                    if (have.Add(s.mem.Id)) scored.Add(s);
            }

            return scored.Take(take).Select(x => x.mem).ToList();
        }



        private static void ApplyGainInPlace(short[] pcm, float gain)
        {
            if (Math.Abs(gain - 1f) < 1e-6f) return;
            for (int i = 0; i < pcm.Length; i++)
            {
                int v = (int)Math.Round(pcm[i] * gain);
                if (v > short.MaxValue) v = short.MaxValue;
                else if (v < short.MinValue) v = short.MinValue;
                pcm[i] = (short)v;
            }
        }

        public float Novelty(float[] emb)
        {
            if (emb == null || emb.Length == 0) return 1f; // treat empty as “very novel”
            return _graph.Novelty(emb);
        }

        static void NormalizeInPlace(float[] v)
        {
            double s = 0; for (int i = 0; i < v.Length; i++) s += (double)v[i] * v[i];
            if (s <= 0) return;
            float inv = (float)(1.0 / Math.Sqrt(s));
            for (int i = 0; i < v.Length; i++) v[i] *= inv;
        }
        /// <summary>
        /// Reinforce overlap events with context: who overlapped, did we yield,
        /// and how loud the overlapping unit was. Also updates the graph’s overlap stats.
        /// </summary>
        private void ReinforceOverlap(string src, bool weYielded, float overlapRms)
        {
            _graph.NoteOverlap(src, weYielded);
        
            // Source weighting: client > self > youtube/other
            double srcBias =
                src.Equals("awareness:client", StringComparison.OrdinalIgnoreCase) ? 0.35 :
                src.Contains("self", StringComparison.OrdinalIgnoreCase) ? 0.22 :
                                                                                     0.15;

            // Ambient pressure from scene + the overlap unit loudness
            var ambient = C01((_sceneRms - 0.020f) * 8.0f);       // 0..1
            var local = C01((overlapRms - 0.018f) * 9.0f);     // 0..1
            var pressure = C01(0.6 * ambient + 0.4 * local);      // blend

            // If we *didn’t* yield under pressure → negative reinforcement.
            // If we *did* yield under pressure → positive reinforcement.
            double delta = weYielded
                ? (+0.15 + 0.45 * pressure)     // high pressure + yielded → stronger reward
                : (-0.10 - 0.40 * pressure);    // high pressure + didn’t yield → stronger penalty

            // Fold source bias in (client interruptions matter more).
            double reward01 = C01(0.50 + srcBias + delta);

            _reward.Record(reward01);
            ReweightRetrievalFromReward(reward01);
        }

        /// <summary>
        /// Shape a base retention score using global reward, ambient pressure,
        /// novelty, source bias, and recent yield rate.
        /// </summary>
        private float ScalePersistenceScore(float baseScore, in Prosody pros, float novelty, string sourceRef)
        {
            // Knob: downweight retention for self-spoken units
            const float SelfBias = 0.85f; // 1.00 = neutral, <1 trims retention for "scene:self"

            // Global reward factor (slow EMA from recent outcomes)
            float g = (float)C01(_reward.Factor(0.25)); // ~0.75..1.25; we’ll clamp further below

            // Ambient pressure → keep fewer units when loud chaos
            float pressure = C01f((_sceneRms - 0.020f) * 6.0f);           // 0..1
            float pressureCut = 1f - 0.25f * pressure;                    // up to -25%

            // Novelty preference (mild)
            float noveltyBoost = 1f + 0.20f * (novelty - 0.5f);           // ~0.9..1.1

            // Source bias (client > self > youtube/other) — you’re using "scene" here, so this is mostly neutral,
            // but leaving it in for future sourceRef variations.
            float srcBias =
                sourceRef.EndsWith(":client", StringComparison.OrdinalIgnoreCase) ? 1.15f :
                sourceRef.EndsWith(":self",   StringComparison.OrdinalIgnoreCase) ? SelfBias :
                sourceRef.EndsWith(":youtube",StringComparison.OrdinalIgnoreCase) ? 0.95f  :
                                                                                     1.00f;

            // If we’re often yielding to the client, reduce clutter a bit
            float yieldRate = (float)_graph.YieldRateFor("awareness:client");      // 0..1
            float yieldTrim = 1f - 0.20f * yieldRate;                              // up to -20%

            // Extremely quiet + low-novelty units tend to be boring → slight trim
            if (pros.EnergyRms < 0.015f && novelty < 0.25f) srcBias *= 0.90f;

            // Compose
            float scaled = baseScore * g * pressureCut * noveltyBoost * srcBias * yieldTrim;

            // Final guard rails
            scaled = MathF.Min(1f, MathF.Max(0f, scaled));
            return scaled;
        }

        /// <summary>
        /// Reward shaping for actuator outcomes, weighted by boredom and outcome text.
        /// </summary>
        private void ReinforceActuation(bool ok, string? outcome, long now)
        {
            // When bored, successful actions are more valuable; failures are less punishing.
            float bored = _graph.Boredom; // 0..1

            double pos = 0.62 + 0.25 * bored;   // 0.62..0.87
            double neg = 0.38 - 0.20 * bored;   // 0.38..0.18

            double r = ok ? pos : neg;

            if (!string.IsNullOrWhiteSpace(outcome))
            {
                var o = outcome.ToLowerInvariant();
                if (ok && (o.Contains("no-op") || o.Contains("noop") || o.Contains("idle")))
                    r -= 0.08;                       // don’t over-reward empty successes
                if (!ok && (o.Contains("timeout") || o.Contains("unreachable")))
                    r -= 0.05;                       // timeouts are a bit worse than generic failure
            }

            _reward.Record(C01(r));
            ReweightRetrievalFromReward(C01(r));
        }
        public bool TryGetJointMeanSince(long sinceMs, out float[] mean)
    => _jointRing.TryMeanSince(sinceMs, out mean, minSamples: 4);
    }
}

namespace MACKDEV.AI
{
    public sealed class RetrievalService
    {
        private readonly IVectorSearch _vector;
        private readonly IGraphFeatureProvider _features;
        private readonly IBlendedRanker _ranker;
        private readonly IClock _clock;
        private readonly IWorkingSet _workingSet;
        private readonly IServiceProvider _services;
        private readonly InMemoryGraph _inMemoryGraph;

        public RetrievalService(
            IServiceProvider services, InMemoryGraph inMemoryGraph,
            IVectorSearch vector,
            IGraphFeatureProvider features,
            IBlendedRanker ranker,
            IClock clock,
            IWorkingSet workingSet)
        {
            _vector = vector;
            _features = features;
            _ranker = ranker;
            _clock = clock;
            _workingSet = workingSet;
            _services = services;
            _inMemoryGraph = inMemoryGraph;
        }

        public async Task<IReadOnlyList<ScoredCandidate>> RetrieveAsync(
            string query,
            int topK,
            CancellationToken ct)
        {
            // 1) Vector search (topK is your memory bandwidth budget)
            var vectorCandidates = await _vector.SearchAsync(query, topK: topK, ct);
            if (vectorCandidates == null || vectorCandidates.Count == 0)
                return Array.Empty<ScoredCandidate>();

            // 2) Pull graph features for only those IDs
            var candidateIds = vectorCandidates.Select(c => c.Id).ToArray();
            var now = _clock?.UtcNow ?? DateTimeOffset.UtcNow;
            var rankCtx = new RankContext { NowUtc = now };

            // 3) DB dip: features
            var graphFeaturesById = await _features.GetFeaturesAsync(candidateIds, rankCtx, ct);

            // 4) Blend
            var ranked = _ranker.Rank(vectorCandidates, graphFeaturesById, ct);

            // 5) Materialize top-N (below your in-memory working-set budget)
            var selected = ranked.Take(24).ToList(); // tune per memory budget
            await _workingSet.UpsertAsync(selected, ct); // keep this name consistent where you later reference it

            // neighborhood expansion
            var expander = _services.GetService<IGraphNeighborhoodExpander>();
            if (expander != null && selected.Count > 0)
            {
                var perSeedBudget = 6;
                var seeds = selected.Select(s => s.Id).ToArray();

                var neighborhoods = await expander.ExpandAsync(seeds, perSeedBudget, rankCtx, ct);
                foreach (var nb in neighborhoods)
                    _inMemoryGraph.UpsertNeighborhood(nb.SeedId, nb.Neighbors, now);

                var neighborIds = neighborhoods
                    .SelectMany(n => n.Neighbors.Take(3))
                    .Select(n => n.Id)
                    .Distinct(StringComparer.OrdinalIgnoreCase)
                    .ToArray();

                if (neighborIds.Length > 0)
                    await _workingSet.UpsertIdsAsync(neighborIds, ct); // add helper as shown earlier
            }
            // === End: Topic-aware neighborhood expansion ===

            return ranked;
        }
    }
}
namespace MACKDEV.AI
{
    using System.Collections.Generic;
    using System.Linq;
    using System.Threading;
    using System.Threading.Tasks;
    using GraphAwareRetrieval;

    internal static class WorkingSetExtensions
    {
        public static ValueTask UpsertIdsAsync(this IWorkingSet ws, IEnumerable<string> ids, CancellationToken ct = default)
        {
            var items = (ids ?? Enumerable.Empty<string>())
                        .Where(id => !string.IsNullOrWhiteSpace(id))
                        .Distinct()
                        .Select(id => new ScoredCandidate { Id = id, VectorScore = 0f, FinalScore = 0f })
                        .ToList();
            return ws.UpsertAsync(items, ct);
        }
    }
}
namespace MACKDEV.AI
{
    using System;
    using System.Collections.Generic;
    using System.Linq;
    public sealed class AssocBuffer
    {
        private readonly int _windowMs;
        private readonly LinkedList<(long ts, string key)> _events = new();
        private readonly Dictionary<string, Dictionary<string, int>> _co = new();


        public AssocBuffer(int windowMs = 300) { _windowMs = Math.Max(50, windowMs); }

        public List<string> RecentKeys(long now, int withinMs = 900)
        {
            // Return distinct keys observed within the last `withinMs`
            long cut = now - Math.Max(50, withinMs);
            var set = new HashSet<string>();
            for (var it = _events.Last; it != null; it = it.Previous)
            {
                var (ts, key) = it.Value;
                if (ts < cut) break;
                set.Add(key);
            }
            return set.ToList();
        }
        public void Observe(long ts, string key)
        {
            // prune
            long cutoff = ts - _windowMs;
            while (_events.First is { } n && n.Value.ts < cutoff) _events.RemoveFirst();
            // add & update counts with neighbors
            var node = _events.AddLast((ts, key));
            for (var it = _events.First; it != null; it = it.Next)
            {
                var (t2, k2) = it.Value;
                if (Math.Abs(t2 - ts) <= _windowMs && k2 != key)
                {
                    if (!_co.TryGetValue(key, out var m)) _co[key] = m = new();
                    if (!m.ContainsKey(k2)) m[k2] = 0; m[k2]++;
                }
            }
        }


        public List<(string key, int count)> TopCoOccurring(string key, int k = 5)
        {
            if (!_co.TryGetValue(key, out var m)) return new();
            return m.OrderByDescending(p => p.Value).Take(k).Select(p => (p.Key, p.Value)).ToList();
        }
    }
}
namespace MACKDEV.AI
{
    public interface IRewardScaler
    {
        // Record a reward in [0..1], where 1 = “good”, 0 = “bad”
        void Record(double reward01);
        // Return a multiplicative factor around 1.0. gain ~0.2–0.4 is sensible.
        double Factor(double gain = 0.3);
        double Mean { get; }
    }

    /// <summary>EMA-based reward scaler. ~20 lines, thread-safe.</summary>
    public sealed class RewardScaler : IRewardScaler
    {
        private double _ema = 0.5; // neutral to start
        private readonly double _alpha;
        private readonly object _lock = new();

        public RewardScaler(double alpha = 0.05) { _alpha = Math.Clamp(alpha, 0.001, 0.5); }

        public void Record(double reward01)
        {
            var r = Math.Clamp(reward01, 0.0, 1.0);
            lock (_lock) _ema = (1.0 - _alpha) * _ema + _alpha * r;
        }

        public double Factor(double gain = 0.3)
        {
            // Map mean [0..1] → factor ~ [1-gain .. 1+gain]
            var g = Math.Clamp(gain, 0.0, 1.0);
            double span = 2.0 * (_ema - 0.5); // [-1..+1]
            return 1.0 + g * span;
        }

        public double Mean { get { lock (_lock) return _ema; } }

        public void ImportMean(double mean) { lock (_lock) _ema = Math.Clamp(mean, 0.0, 1.0); }
    }
}

namespace MACKDEV.AI
{
    /// <summary>
    /// Thread-safe rolling buffer of joint embeddings (e.g., 16D from SimpleJointProjector).
    /// Keeps at most KeepMs worth of (ts, vec). Provides mean over a recent window.
    /// </summary>
    public sealed class JointSnapshotRing
    {
        private readonly object _lock = new();
        private readonly long _keepMs;
        private readonly List<(long ts, float[] v)> _buf = new();

        public int Dim { get; }
        public long KeepMs => _keepMs;

        public JointSnapshotRing(int dim = 16, long keepMs = 180_000)
        {
            Dim = Math.Max(1, dim);
            _keepMs = Math.Max(10_000, keepMs);
        }

        public void Add(long tsMs, ReadOnlySpan<float> v)
        {
            if (v.Length == 0) return;
            var copy = new float[Dim];
            int n = Math.Min(Dim, v.Length);
            for (int i = 0; i < n; i++) copy[i] = v[i];

            lock (_lock)
            {
                _buf.Add((tsMs, copy));
                Prune(tsMs);
            }
        }

        public bool TryMeanSince(long sinceMs, out float[] mean, int minSamples = 4)
        {
            mean = new float[Dim];
            int count = 0;
            lock (_lock)
            {
                for (int i = _buf.Count - 1; i >= 0; i--)
                {
                    var (ts, v) = _buf[i];
                    if (ts < sinceMs) break;
                    count++;
                    for (int d = 0; d < Dim; d++) mean[d] += v[d];
                }
            }
            if (count < minSamples) { mean = Array.Empty<float>(); return false; }
            for (int d = 0; d < Dim; d++) mean[d] /= count;
            return true;
        }

        private void Prune(long nowMs)
        {
            var cutoff = nowMs - _keepMs;
            int keepFrom = 0;
            while (keepFrom < _buf.Count && _buf[keepFrom].ts < cutoff) keepFrom++;
            if (keepFrom > 0) _buf.RemoveRange(0, keepFrom);
        }
    }
}



namespace MACKDEV.AI
{
    using System.Numerics;
    using Persistence;

    /// <summary>
    /// Maintains a rolling pool of "thought shards" built from joint (A/V) snapshots,
    /// computes attention (salience) + surprise (expectation gap), and
    /// surfaces a current "intent" vector + optional speak trigger.
    /// </summary>
    public sealed class ThoughtEngine
    {

        private float _curiosity01; // 0..1 decays
        public float Curiosity01 { get { lock (_lock) return _curiosity01; } }

        public sealed class Thought
        {
            public long TsMs;
            public float[] Joint;       // normalized 16-D (SimpleJointProjector space)
            public string Hypothesis;   // short hypothesis/label
            public float Salience01;    // attention weight 0..1
            public float Valence01;     // rough positive/negative 0..1
            public float Arousal01;     // activation/energy 0..1
        }
        public event Action<MindTelemetry>? OnTelemetry;
        private float[]? _intentEma;
        private readonly InMemoryGraph _graph;
        private readonly IBatchingMemoryStore _mem;
        private readonly object _lock = new();
        private readonly List<Thought> _pool = new();     // rolling pool
        private const int PoolCap = 128;
        private long _lastTickMs = 0;
        private float[]? _runningExpectation;             // EMA of joint (expectation)
        private float _expectAlpha = 0.08f;               // expectation smoothness

        // Speak heuristics
        private long _lastSpeakTriggerMs = 0;
        private float _lastSurprise = 0f;
        private float[]? _currentIntent;                  // smoothed joint intent (maps well to audio with your joint projector)
        private float _intentAlpha = 0.18f;               // intent EMA
        private readonly float[] _tmp16 = new float[16];  // scratch

        public float[]? CurrentIntent
        {
            get { lock (_lock) return _currentIntent?.ToArray(); }
        }
        public float[]? ExportExpectation() { lock (_lock) return _runningExpectation?.ToArray(); }
        public float[]? ExportIntentEma() { lock (_lock) return _intentEma?.ToArray(); }
        public List<(long ts, float sal, string hyp)> ExportRecentLight(int k)
        {
            lock (_lock)
                return _pool.TakeLast(Math.Max(1, k))
                    .Select(t => (t.TsMs, t.Salience01, t.Hypothesis)).ToList();
        }
        public void ImportExpectation(float[]? e) { lock (_lock) _runningExpectation = e?.ToArray(); }
        public void ImportIntentEma(float[]? ema, float[]? cur) { lock (_lock) { _intentEma = ema?.ToArray(); _currentIntent = cur?.ToArray(); } }
        public void ImportRecentFromLight(IEnumerable<(long ts, float sal, string hyp)> rows)
        {
            lock (_lock)
            {
                _pool.Clear();
                foreach (var (ts, s, h) in rows)
                    _pool.Add(new Thought { TsMs = ts, Joint = new float[16], Hypothesis = h, Salience01 = s, Valence01 = 0.5f, Arousal01 = 0.5f });
            }
        }

        public ThoughtEngine(InMemoryGraph graph, IBatchingMemoryStore mem)
        {
            _graph = graph;
            _mem = mem;
        }

        public void Tick(long now, float[]? lastClientEmb, float ambientRms, CancellationToken ct = default)
        {
            if (now - _lastTickMs < 150) return; // ~6-7 Hz
            _lastTickMs = now;

            // 1) Pull recent joints (~2s)
            var joints = _graph.SnapshotJointsSince(now - 2000, max: 64);
            if (joints.Count == 0) return;

            // 2) Compute expectation + surprise on the newest
            var (ts, j) = joints[^1];
            NormalizeInPlace(j);

            //  keep the rolling intent hot (prefers ROI when fresh)
            UpdateIntent(now, j);
            var surprise = UpdateExpectationAndSurprise(j);

            // 3) Update attention (salience)
            var attention = ComputeAttention(joints, now, ambientRms, out float meanActivity);


            // Motion tag from ROI trajectory
            var (ok, dir, mag) = _graph.RoiMotion(now, 600);
            var motionTag = ok && mag > 0.25f ? (dir < 0 ? "motion_left" : dir > 0 ? "motion_right" : null) : null;

            // Collect recent affordances
            List<string> recentTags;
            lock (_lock)
            {
                recentTags = _afford.Where(a => now - a.ts <= 2500).Select(a => a.tag).Distinct().ToList();
                if (motionTag != null && !recentTags.Contains(motionTag)) recentTags.Add(motionTag);
            }
            if (recentTags.Count > 0)
                _ = _mem.EnqueueAsync(MemRows.Thought($"afford:{string.Join(",", recentTags)}", now), ct);

     

            // --- Telemetry emit (eyes/ears/self-awareness) ---
            {
                // Visual openness = how “fresh” the ROI is
                _graph.TryGetRoiJoint(now, out _, out var roiFresh);

                // Auditory openness = inverse of ambient pressure
                // (same mapping used in attention; keep it consistent)
                var pressure = Math.Clamp((ambientRms - 0.02f) * 6f, 0f, 1f);
                var earsOpen = Math.Clamp(1f - 0.7f * pressure, 0f, 1f);

                var mt = new MindTelemetry
                {
                    TsMs = now,
                    Attention01 = attention,
                    Surprise01 = surprise,
                    Curiosity01 = Curiosity01,
                    EyesOpen01 = roiFresh,
                    EarsOpen01 = earsOpen,
                    MeanActivity01 = meanActivity,
                    AmbientRms = ambientRms,
                    AffordTags = recentTags.ToArray(),
                    Intent16 = _currentIntent?.ToArray() ?? Array.Empty<float>(),
                    NewestJoint16 = j.ToArray()
                };

                // Let the Cortex enrich with talk/dream/turn-taking and ship it outward
                OnTelemetry?.Invoke(mt);
            
            }

            // 4) Hypothesize
            var hyp = HypothesisFor(j, attention, surprise);
            if (recentTags.Count > 0) hyp += " [" + string.Join(",", recentTags) + "]";

            lock (_lock)
            {
                _pool.Add(new Thought
                {
                    TsMs = now,
                    Joint = j.ToArray(),
                    Hypothesis = hyp,
                    Salience01 = attention,
                    Valence01 = 0.5f,
                    Arousal01 = 0.5f
                });
                while (_pool.Count > PoolCap) _pool.RemoveAt(0);
            }


            // 5) Log interesting thoughts sometimes
            if (surprise > 0.45f || attention > 0.6f)
            {
                _ = _mem.EnqueueAsync(MemRows.Thought($"thought: {hyp} surpr={surprise:F2} attn={attention:F2}", now), ct);
            }

            _lastSurprise = surprise;
             // Outcome-coupled curiosity: high surprise + low client-yield → be more investigative
       var yield = _graph.YieldRateFor("awareness:client"); // 0..1
       if (surprise > 0.55f && yield < 0.25f)
       {
           var boost = Math.Clamp((float)((surprise - 0.55) * 2.0), 0f, 1f); // 0..1
                lock (_lock)
                    _curiosity01 = MathF.Max(_curiosity01 * 0.85f,
                                             0.5f * boost + 0.5f * (1f - (float)yield));
                // Temporarily lower silence requirement in the core graph
                _graph.ApplyCuriosity(now, silenceScale01: 0.75f, durationMs: 3000);
       }
       else
       {
           lock (_lock) _curiosity01 *= 0.98f; // decay
       }
        }
        public float LastSurprise => _lastSurprise;
        private readonly List<(long ts, string tag)> _afford = new();

        public void ObserveAffordances(long now, IEnumerable<string> tags)
        {
            lock (_lock)
            {
                foreach (var t in tags) _afford.Add((now, t));
                // keep ~5s
                long cut = now - 5000;
                while (_afford.Count > 0 && _afford[0].ts < cut) _afford.RemoveAt(0);
            }
        }
        private void UpdateIntent(long now, float[] newestJoint)
        {
            // Prefer ROI joint when fresh (it’s what the eyes are on)
            _graph.TryGetRoiJoint(now, out var roi, out var roiFresh);
            var src = (roiFresh > 0.35f && roi != null) ? roi : newestJoint;

            if (_intentEma == null || _intentEma.Length != src.Length)
                _intentEma = src.ToArray();
            else
                for (int i = 0; i < src.Length; i++)
                    _intentEma[i] = _intentEma[i] + _intentAlpha * (src[i] - _intentEma[i]);

            lock (_lock) _currentIntent = _intentEma.ToArray();
        }

        /// <summary>Return true when we should speak now, and expose the intent to bias speaking.</summary>
        public bool ShouldSpeakNow(long now, out float[]? intentOut)
        {
            intentOut = null;

            // Fresh ROI bias = "eyes open" → speak when salient *and* surprising.
            _graph.TryGetRoiJoint(now, out var roi, out var roiFresh);
            var surprised = _lastSurprise > (roiFresh > 0.3f ? 0.35f : 0.55f);

            // Don’t chatter continuously; minimum gap
            bool cooldown = (now - _lastSpeakTriggerMs) >= 900;

            // If we’re not surprised, still allow if attention stays high for a bit
            float meanSal = MeanSalience(lastMs: 1200);

            bool hasFreshAfford;
               lock (_lock) hasFreshAfford = _afford.Any(a => now - a.ts <= 900);

            bool trigger = cooldown && (surprised || meanSal > 0.65f || hasFreshAfford);

            if (trigger)
            {
                _lastSpeakTriggerMs = now;
                lock (_lock)
                    intentOut = _currentIntent?.ToArray();
                return true;
            }
            return false;
        }

        // ---------- internals ----------

        private float UpdateExpectationAndSurprise(float[] j)
        {
            if (_runningExpectation == null)
            {
                _runningExpectation = j.ToArray();
                return 0.0f;
            }
            // EMA: expectation <- expectation + a * (obs - expectation)
            for (int i = 0; i < j.Length; i++)
                _runningExpectation[i] = _runningExpectation[i] + _expectAlpha * (j[i] - _runningExpectation[i]);

            var cos = CosSim(j, _runningExpectation);
            if (float.IsNaN(cos) || float.IsInfinity(cos)) cos = 0f;
            var surprise = 1f - Math.Clamp(cos, 0f, 1f);
            return surprise;
        }

        private float ComputeAttention(List<(long ts, float[] j)> joints, long now, float ambientRms, out float meanActivity)
        {
            // Simple: recent magnitude variance + ROI freshness + "voice soon?" awareness via yield rate
            meanActivity = 0.5f;
            _graph.TryGetRoiJoint(now, out _, out var roiFresh);
            var yield = _graph.YieldRateFor("awareness:client"); // 0..1

            // local dynamics: how much the joint moved in last N snapshots
            double acc = 0; int n = 0;
            for (int i = 1; i < joints.Count; i++)
            {
                var a = joints[i - 1].j; var b = joints[i].j;
                var d = 1f - CosSim(a, b);
                acc += d; n++;
            }
            var dyn = (float)(n > 0 ? acc / n : 0);
            dyn = Math.Clamp(dyn * 1.8f, 0f, 1f);

            // ambient RMS depresses attention slightly (we "listen" more quietly)
            var pressure = Math.Clamp((ambientRms - 0.02f) * 6f, 0f, 1f);

            var attn = Math.Clamp(0.25f + 0.55f * dyn + 0.20f * roiFresh + 0.15f * (float)yield - 0.20f * pressure, 0f, 1f);
            meanActivity = 0.35f + 0.6f * dyn;
            return attn;
        }

        private static string HypothesisFor(float[] j, float attn, float surprise)
        {
            // Tiny readable tag to help you debug.
            if (surprise > 0.6f && attn > 0.6f) return "change:salient";
            if (surprise > 0.6f) return "change";
            if (attn > 0.7f) return "focus";
            return "idle";
        }

        private static void NormalizeInPlace(float[] v)
        {
            double s = 0; for (int i = 0; i < v.Length; i++) s += v[i] * v[i];
            if (s <= 0) return;
            float inv = (float)(1.0 / Math.Sqrt(s));
            for (int i = 0; i < v.Length; i++) v[i] *= inv;
        }

        private static float CosSim(float[] a, float[] b)
        {
            // SIMD path for speed on larger dims (16 fits well)
            int n = a.Length;
            int step = Vector<float>.Count;
            int i = 0;
            Vector<float> vd = Vector<float>.Zero, va2 = Vector<float>.Zero, vb2 = Vector<float>.Zero;
            for (; i + step <= n; i += step)
            {
                var va = new Vector<float>(a, i);
                var vb = new Vector<float>(b, i);
                vd += va * vb;
                va2 += va * va;
                vb2 += vb * vb;
            }
            float dot = 0, sa = 0, sb = 0;
            for (int k = 0; k < step; k++)
            {
                dot += vd[k]; sa += va2[k]; sb += vb2[k];
            }
            for (; i < n; i++)
            {
                dot += a[i] * b[i];
                sa += a[i] * a[i];
                sb += b[i] * b[i];
            }
            var denom = MathF.Sqrt(sa) * MathF.Sqrt(sb) + 1e-9f;
            var c = dot / denom;
            return float.IsFinite(c) ? c : 0f;
        }

        private float MeanSalience(int lastMs)
        {
            long cut = _lastTickMs - lastMs;
            int n = 0; double s = 0;
            lock (_lock)
            {
                for (int i = _pool.Count - 1; i >= 0; i--)
                {
                    if (_pool[i].TsMs < cut) break;
                    s += _pool[i].Salience01; n++;
                }
            }
            return n > 0 ? (float)(s / n) : 0.0f;
        }
    }
}


namespace MACKDEV.AI
{
    using System.Drawing;
    using System.Linq;

    public static class VisualAffordance
    {
        // roiEmb72: output of VisionEmbedV2 (64 gray + 8 orientation bins)
        public static string[] Detect(Rectangle roi, int frameW, int frameH, float[] roiEmb72)
        {
            var tags = new List<string>();

            if (roi.Width <= 0 || roi.Height <= 0 || roiEmb72 == null || roiEmb72.Length < 72) return tags.ToArray();

            double areaFrac = (double)roi.Width * roi.Height / Math.Max(1.0, (double)frameW * frameH);
            double ar = (double)roi.Width / Math.Max(1, roi.Height);

            // orientations: 8 bins live in roiEmb72[64..71]
            var bins = new float[8];
            Array.Copy(roiEmb72, 64, bins, 0, 8);
            double sum = bins.Sum(b => Math.Abs(b)) + 1e-9;
            double peak = bins.Max(b => Math.Abs(b));

            // entropy (broad content vs single strong orientation)
            double entropy = 0;
            for (int i = 0; i < 8; i++)
            {
                double p = Math.Abs(bins[i]) / sum;
                if (p > 1e-12) entropy -= p * Math.Log(p, 2.0);
            }

            // rectilinear (screen/text-ish): strong horizontal/vertical edges
            double horiz = Math.Abs(bins[0]) + Math.Abs(bins[4]);  // 0°, 180°
            double vert = Math.Abs(bins[2]) + Math.Abs(bins[6]);  // 90°, 270°
            double recti = (horiz + vert) / sum;

            // Face-ish: medium area, near-square, high entropy (not a single strong orientation), not super low texture
            bool faceish =
                areaFrac >= 0.06 && areaFrac <= 0.40 &&
                ar >= 0.75 && ar <= 1.5 &&
                entropy >= 2.0 && (peak / sum) < 0.35;

            if (recti > 0.62 && areaFrac >= 0.03) tags.Add("screen_text");
            if (faceish) tags.Add("face");

            return tags.ToArray();
        }
    }
}

namespace MACKDEV.AI
{
    public sealed class MindTelemetry
    {
        public long TsMs { get; set; }

        // Core cognition
        public float Attention01 { get; set; }   // salience/attentional “zoom”
        public float Surprise01 { get; set; }    // expectation gap
        public float Curiosity01 { get; set; }   // how investigative we feel

        // “Eyes / ears open” human-ish cues
        public float EyesOpen01 { get; set; }    // ROI “freshness” → visual openness
        public float EarsOpen01 { get; set; }    // low ambient pressure → auditory openness

        // Context & arousal-ish knob
        public float MeanActivity01 { get; set; } // recent joint dynamics
        public float AmbientRms { get; set; }     // scene loudness

        // Social/turn-taking
        public double YieldRateClient { get; set; }  // how often we yield to the user
        public bool SelfTalking { get; set; }        // are we speaking right now?
        public bool DreamMode { get; set; }          // quiet-scene, mind-wandering
        public long LastUserVoiceAgoMs { get; set; } // -1 if unknown

        // Debug/visualization payloads
        public string[] AffordTags { get; set; } = Array.Empty<string>();
        public float[] Intent16 { get; set; } = Array.Empty<float>();
        public float[] NewestJoint16 { get; set; } = Array.Empty<float>();
    }
}

namespace MACKDEV.AI
{
    /// <summary>Low-amplitude brainwave-like modulator (0..1) to vary exploration, dip budgets, etc.</summary>
    public sealed class CognitiveOscillator
    {
        // Periods in ms (loosely theta/gamma flavored)
        public int ThetaMs { get; set; } = 4200;
        public int GammaMs { get; set; } = 90;
        public float ThetaAmp { get; set; } = 0.35f;
        public float GammaAmp { get; set; } = 0.15f;

        public float Value01(long nowMs)
        {
            double th = 0.5 + 0.5 * Math.Sin((nowMs % ThetaMs) * (2 * Math.PI / ThetaMs));
            double ga = 0.5 + 0.5 * Math.Sin((nowMs % GammaMs) * (2 * Math.PI / GammaMs));
            return (float) Math.Clamp(ThetaAmp* th + GammaAmp* ga, 0.0, 1.0);
        }
    }
}

namespace MACKDEV.AI
{
    using System;
    using System.Linq;
    using System.Threading;
    using System.Threading.Tasks;
    /// <summary>
    /// Lightweight "imagination": forms a joint mental frame from TopActive nodes + last intent/ROI,
    /// observes it into the graph, and optionally logs a tiny Thought row. Bounded & non-invasive.
    /// </summary>
    public sealed class ImageryEngine
    {
        private readonly InMemoryGraph _graph;
        private readonly IJointProjector _joint;
        private long _lastStepMs = 0;
        private const int MinIntervalMs = 350;   // don't spam
        private const int TopK = 6;              // blend a few salient anchors

        public ImageryEngine(InMemoryGraph graph, IJointProjector joint)
        {
            _graph = graph; _joint = joint;
        }

        public bool TryStep(long nowMs, float[]? audioIntentEmb, float[]? roiEmb, out float[] mentalFrame)
        {
            mentalFrame = Array.Empty<float>();
            if (nowMs - _lastStepMs < MinIntervalMs) return false;

            // Bail if absolutely nothing to blend
            if (audioIntentEmb == null && roiEmb == null && !_graph.RecentAudioIds(nowMs - 60_000, max: 1).Any())
                return false;

            // NEW: get fresh affordance features to bias mixing
            var fresh = _graph.GetRecentAffordanceKeys(nowMs, windowMs: 1500); // set of "t:*"
            bool hasStroke = fresh.Contains("t:stroke_field") || fresh.Contains("t:screen_text");
            bool hasWideRigid = fresh.Contains("t:wide_rigid");
            bool hasTallRigid = fresh.Contains("t:tall_rigid");
            bool hasLogoish = fresh.Contains("t:logoish");

            float wRoi = 1.2f, wIntent = 1.0f, wRecent = 0.7f;

            if (hasStroke) wRoi += 0.30f;
            if (hasLogoish) wRoi += 0.15f;
            if (hasWideRigid) wRecent += 0.05f;
            if (hasTallRigid) wIntent += 0.05f;

            // Project & mix as before, with adjusted weights
            float[] mix = new float[_joint.JointDim];
            int n = 0;

            if (roiEmb != null && roiEmb.Length > 0)
            {
                var j = _joint.ToJoint(Persistence.Modality.Image, roiEmb);
                AddInPlace(mix, j, wRoi); n++;
            }
            if (audioIntentEmb != null && audioIntentEmb.Length > 0)
            {
                var j = _joint.ToJoint(Persistence.Modality.Audio, audioIntentEmb);
                AddInPlace(mix, j, wIntent); n++;
            }
            foreach (var id in _graph.RecentAudioIds(nowMs - 60_000, max: TopK))
            {
                if (_graph.TryGetAudioEmbedding(id, out var e, out _, out _))
                {
                    var j = _joint.ToJoint(Persistence.Modality.Audio, e);
                    AddInPlace(mix, j, wRecent);
                    n++;
                }
            }

            // NEW: inject tiny deterministic “featurelets” for each fresh affordance (neutral vectors)
            foreach (var key in fresh.Take(4))
            {
                var feature = FeatureletForTag(key);   // 16-D unit-ish
                AddInPlace(mix, feature, 0.22f);      // small nudge; encourages continuity of mental imagery
                n++;
            }

            if (n == 0) return false;
            ScaleInPlace(mix, 1f / n);
            NormalizeInPlace(mix);

            _graph.ObserveJoint(mix, nowMs);
            mentalFrame = mix;
            _lastStepMs = nowMs;
            return true;
        }

        // Deterministic 16-D unit vector from tag string (no external libs).
        private float[] FeatureletForTag(string tag)
        {
            unchecked
            {
                // FNV-1a 32-bit as seed
                uint h = 2166136261;
                foreach (char c in tag) { h ^= c; h *= 16777619; }
                var rnd = new Random((int)h);
                var v = new float[_joint.JointDim];
                double s = 0;
                for (int i = 0; i < v.Length; i++)
                {
                    v[i] = (float)(rnd.NextDouble() * 2 - 1); // [-1,1]
                    s += v[i] * v[i];
                }
                if (s > 1e-9)
                {
                    float inv = (float)(1.0 / Math.Sqrt(s));
                    for (int i = 0; i < v.Length; i++) v[i] *= inv;
                }
                // Reserve last slot (15) for modality code in joint space → damp it
                v[15] *= 0.25f;
                return v;
            }
        }

        private static void AddInPlace(float[] dst, float[] src, float w)
        {
            int d = Math.Min(dst.Length, src.Length);
            for (int i = 0; i < d; i++) dst[i] += src[i] * w;
        }
        private static void ScaleInPlace(float[] v, float s) { for (int i = 0; i < v.Length; i++) v[i] *= s; }
        private static void NormalizeInPlace(float[] v)
        {
            double n2 = 0; for (int i = 0; i < v.Length; i++) n2 += v[i] * v[i];
            if (n2 > 1e-9) { var n = (float)(1.0 / Math.Sqrt(n2)); for (int i = 0; i < v.Length; i++) v[i] *= n; }
        }
    }
}


namespace MACKDEV.AI
{
    using System;
    using System.Collections.Concurrent;
    /// <summary>
    /// Minimal self-proving: track predictions (claims) and their verification outcomes.
    /// You can wire this into retention or edge plasticity later.
    /// </summary>
    public sealed class BeliefLedger
    {
        public sealed record Claim(string Key, long TsMs, float Confidence);
        public sealed record Verdict(int Supports, int Refutes, long LastTsMs);

        private readonly ConcurrentDictionary<string, Verdict> _verdicts = new();

        public void NotePrediction(string key, long nowMs, float confidence)
        {
            _verdicts.AddOrUpdate(key, _ => new Verdict(0, 0, nowMs),
                (_, v) => v with { LastTsMs = nowMs });
        }

        public void NoteObservation(string key, bool supports, long nowMs)
        {
            _verdicts.AddOrUpdate(key,
                _ => supports ? new Verdict(1, 0, nowMs) : new Verdict(0, 1, nowMs),
                (_, v) => supports ? v with { Supports = v.Supports + 1, LastTsMs = nowMs }
                                   : v with { Refutes  = v.Refutes  + 1, LastTsMs = nowMs });
        }

        public bool TryGet(string key, out Verdict verdict) => _verdicts.TryGetValue(key, out verdict!);
    }
}

namespace MACKDEV.AI
{
    using System.Collections.Generic;
    using System.Linq;

    /// <summary>Partial: snapshot & restore of the working activation.</summary>
    public partial class InMemoryGraph
    {
        public sealed record GraphSnapshot(List<(string id, float act)> Top);

        public GraphSnapshot TakeSnapshot(int k, long nowMs)
        {
            var top = TopActive(k, nowMs).Select(id =>
            {
                var a = GetActivation(id, nowMs);
                return (id, a);
            }).ToList();
            return new GraphSnapshot(top);
        }

        public void RestoreSnapshot(GraphSnapshot snap, long nowMs, float boost = 0.35f)
        {
            foreach (var (id, act) in snap.Top)
                BoostActivation(id, boost * (0.5f + 0.5f * act), nowMs);
        }

        // Helper: current activation of a node id (after decay)
        private float GetActivation(string id, long nowMs)
        {
            // mirrors TopActive decay calculation
            // (If you already expose this, use that.)
            return TopActive(256, nowMs).Contains(id) ? 0.5f : 0.0f;
        }
    }
}



namespace MACKDEV.AI
{
    using System.IO;
    using System.Text.Json;
    using System.Threading.Tasks;

    /// <summary>Serialize/deserialize working snapshot for restoration on restart.</summary>
    public static class ActiveMindSnapshot
    {
        private static readonly JsonSerializerOptions Opt = new() { WriteIndented = false };
        public static string DefaultPath => Path.Combine(Dir(), "active_mind_snapshot.json");

        public static async Task SaveAsync(InMemoryGraph g, string path, long nowMs)
        {
            var snap = g.TakeSnapshot(96, nowMs);
            var json = JsonSerializer.Serialize(snap, Opt);
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            await File.WriteAllTextAsync(path, json);
        }

        public static async Task<bool> TryRestoreAsync(InMemoryGraph g, string path, long nowMs)
        {
            if (!File.Exists(path)) return false;
            var json = await File.ReadAllTextAsync(path);
            var snap = JsonSerializer.Deserialize<InMemoryGraph.GraphSnapshot>(json);
            if (snap == null) return false;
            g.RestoreSnapshot(snap, nowMs);
            return true;
        }

        private static string Dir()
        {
            var root = System.Environment.GetFolderPath(System.Environment.SpecialFolder.LocalApplicationData);
            return Path.Combine(root, "MACKDEV", "Mind");
        }
    }
}

namespace MACKDEV.AI
{
    using System.Text.Json;
    using System.Collections.Generic;

    public sealed class MindStateV2
    {
        public long NowMs { get; set; }
        public double RewardMean { get; set; }
        public float OscThetaAmp { get; set; }
        public float OscGammaAmp { get; set; }

        public long Te_LastTickMs { get; set; }
        public float[]? Te_Expectation { get; set; }
        public float[]? Te_IntentEma { get; set; }
        public float[]? Te_CurrentIntent { get; set; }
        public List<(long ts, float sal, string hyp)> Te_Recent { get; set; } = new();

        public List<(long ts, float[] v)> JointRing { get; set; } = new();
        public List<(string id, float act)> Activation { get; set; } = new();

        public float Boredom { get; set; }
        public float NoveltyEma { get; set; }
        public float[]? RoiJoint { get; set; }
        public long RoiMs { get; set; }
    }

    public static class ActiveMindSnapshotV2
    {
    
        public static async Task<bool> TryRestoreAsync(
    InMemoryGraph g, ThoughtEngine te, IRewardScaler reward, CognitiveOscillator osc,
    string path, long now, CancellationToken ct = default)
        {
            static async Task<MindStateV2?> ReadJsonAsync(string p, CancellationToken ct2)
            {
                if (!File.Exists(p)) return null;
                using var fs = new FileStream(p, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
                using var sr = new StreamReader(fs);
                var json = await sr.ReadToEndAsync().ConfigureAwait(false);
                return System.Text.Json.JsonSerializer.Deserialize<MindStateV2>(json, Opt);
            }

            const int attempts = 3;
            for (int i = 0; i < attempts; i++)
            {
                try
                {
                    var s = await ReadJsonAsync(path, ct).ConfigureAwait(false)
                         ?? await ReadJsonAsync(path + ".bak", ct).ConfigureAwait(false);
                    if (s == null) return false;

                    g.ImportJointRing(s.JointRing);
                    g.RestoreActivation(s.Activation, now);
                    g.SetDrives(s.NoveltyEma, s.Boredom);
                    if (s.RoiJoint != null) g.SetRoiJoint(s.RoiJoint, now);

                    te.ImportExpectation(s.Te_Expectation);
                    te.ImportIntentEma(s.Te_IntentEma, s.Te_CurrentIntent);
                    te.ImportRecentFromLight(s.Te_Recent);

                    if (reward is RewardScaler rs) rs.ImportMean(Math.Clamp(s.RewardMean, 0, 1));
                    osc.ThetaAmp = s.OscThetaAmp; osc.GammaAmp = s.OscGammaAmp;
                    return true;
                }
                catch (IOException) { await Task.Delay(30, ct); }
                catch (System.Text.Json.JsonException) { await Task.Delay(30, ct); }
            }
            return false;
        }
        private static readonly JsonSerializerOptions Opt = new() { WriteIndented = false };
        public static string DefaultPath => Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "MACKDEV", "Mind", "active_mind_snapshot_v2.json");

        // Cross-process coordination
        private static readonly Mutex SaveMutex = new(initiallyOwned: false, name: @"Global\MACKDEV.ActiveMindSnapshotV2");
        // In-process async gate (await-friendly)
        private static readonly SemaphoreSlim InprocSaveGate = new(1, 1);
        private static int _tmpCounter = 0;

        public static async Task SaveAsync(
            InMemoryGraph g, ThoughtEngine te, IRewardScaler reward, CognitiveOscillator osc,
            string path, long now, CancellationToken ct = default)
        {
            var s = new MindStateV2
            {
                NowMs = now,
                RewardMean = reward.Mean,
                OscThetaAmp = osc.ThetaAmp,
                OscGammaAmp = osc.GammaAmp,
                Te_LastTickMs = now,
                Te_Expectation = te.ExportExpectation(),
                Te_IntentEma = te.ExportIntentEma(),
                Te_CurrentIntent = te.CurrentIntent,
                Te_Recent = te.ExportRecentLight(48),
                JointRing = g.ExportJointRing(keep: 60),
                Activation = g.TakeActivationSnapshot(96, now),
                Boredom = g.Boredom,
                NoveltyEma = g.NoveltyEma
            };
            if (g.TryGetRoiJoint(now, out var rj, out var fresh) && rj != null && fresh > 0f)
            { s.RoiJoint = rj; s.RoiMs = now; }

            var dir = Path.GetDirectoryName(path)!;
            Directory.CreateDirectory(dir);

            var json = System.Text.Json.JsonSerializer.Serialize(s, Opt);

            // 1) Write to a unique temp file asynchronously (no mutex yet)
            var tmp = path + $".{Environment.ProcessId}.{Interlocked.Increment(ref _tmpCounter)}.tmp";
            var bak = path + ".bak";
            await InprocSaveGate.WaitAsync(ct);
            for (int attempt = 0; attempt < 3; attempt++)
            {
                bool lockTaken = false;
                try
                {
                    try
                    {
                        // Treat abandoned as success (we become the owner)
                        lockTaken = SaveMutex.WaitOne(TimeSpan.FromMilliseconds(120));
                    }
                    catch (AbandonedMutexException)
                    {
                        lockTaken = true;
                    }

                    if (!lockTaken) { await Task.Delay(25, ct); continue; }

                    await File.WriteAllTextAsync(tmp, json, ct).ConfigureAwait(false);
                    if (File.Exists(path))
                        File.Replace(tmp, path, bak, ignoreMetadataErrors: true);
                    else
                        File.Move(tmp, path, overwrite: true);
                    return;
                }
                catch (IOException) { await Task.Delay(30, ct); }
                finally
                {
                    // Best-effort cleanup + safe release
                    try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
                    if (lockTaken)
                    {
                        try { SaveMutex.ReleaseMutex(); }
                        catch (ApplicationException) { /* we didn't own it; ignore */ }
                        catch (AbandonedMutexException) { /* already abandoned; ignore */ }
                    }
                }
            }
        }
    }
}
namespace MACKDEV.AI
{
    public static class AudioDSP
    {
        public static float Rms(short[] pcm)
        {
            if (pcm == null || pcm.Length == 0) return 0f;
            double s = 0; for (int i = 0; i < pcm.Length; i++) { double x = pcm[i] / 32768.0; s += x * x; }
            return (float)Math.Sqrt(s / pcm.Length);
        }
        public static float Zcr(short[] pcm)
        {
            if (pcm == null || pcm.Length < 2) return 1f;
            int z = 0; bool prev = pcm[0] >= 0;
            for (int i = 1; i < pcm.Length; i++) { bool cur = pcm[i] >= 0; if (cur != prev) z++; prev = cur; }
            return (float)z / (pcm.Length - 1);
        }
        public static bool HasVoice(short[] pcm, float rmsMin = 0.008f, float zcrMax = 0.25f)
        {
            var rms = Rms(pcm);
            if (rms < rmsMin) return false;
            var zcr = Zcr(pcm);
            return zcr <= zcrMax || rms > (rmsMin * 2f);
        }
    }
}