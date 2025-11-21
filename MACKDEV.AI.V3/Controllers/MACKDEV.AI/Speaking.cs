

namespace MACKDEV.AI
{
    public sealed class SpeakPlan
    {
        public List<AudioUnit> Units { get; } = new();
    }

    public static class Speaking
    {
        private static readonly object _recentLock = new();
        private static readonly Queue<string> _recent = new();
        private static readonly HashSet<string> _recentSet = new();
        private const int RecentCap = 64;
        public static void MarkRecentlyUsed(IEnumerable<string> ids)
        {
            lock (_recentLock)
            {
                foreach (var id in ids)
                {
                    if (string.IsNullOrWhiteSpace(id) || _recentSet.Contains(id)) continue;
                    _recent.Enqueue(id);
                    _recentSet.Add(id);
                    while (_recent.Count > RecentCap) _recentSet.Remove(_recent.Dequeue());
                }
            }
        }
        private static bool IsRecentlyUsed(string? id)
        {
            if (string.IsNullOrWhiteSpace(id)) return false;
            lock (_recentLock) return _recentSet.Contains(id);
        }
        public static SpeakPlan PlanFromInventory(InMemoryGraph graph, IJointProjector? joint, int desiredMs, float[]? intent = null,bool preferConcepts = false,float flashFavBoost = 0.0f)
        {
            var pool = GetAudioPool(graph);
            var plan = new SpeakPlan();
            if (pool.Count == 0 || desiredMs <= 0) return plan;

            // --- Tunables (feel free to tweak) ---
            const int EchoMuteRecentMs = 2200;   // hard block: avoid parroting freshest 2.2s
            const int SoftRecentMs = 5000;       // soft penalty window to push replies away from "just heard"

            const float EchoNearCos = 0.985f; // treat this as "near duplicate"
            const float SamePickCos = 0.97f;  // avoid picking back-to-back near-identical units
                                              // Candidate beam before greedy select (scale with boredom: 0..1)
                        // 32..128 is a good range for smoothness vs. exploration.
            int BeamWidth = (int)Math.Clamp(32 + graph.Boredom * 64, 32, 128);

            long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

            // Optional ROI bias (you had this already)
            float[]? roiJ = null;
            float roiFresh = 0f;
            if (joint != null && graph.TryGetRoiJoint(now, out var j, out var fresh))
            {
                roiJ = j; roiFresh = fresh; // 0..1 freshness
            }

            // Helper
            static float UnitLenMs(in AudioUnit u) => (float)(u.TsEndMs - u.TsStartMs);

            // Use the newest unit as a simple echo reference
            var newest = pool[^1];

            // Base scoring with anti-parrot & ROI bias
            float ScoreBase((float[] emb, AudioUnit unit) x)
            {
                var age = Math.Max(0, now - x.unit.TsEndMs);

                // Age/recency curve:
                //  - hard negative if too fresh (prevents direct echo)
                //  - sweet spot ~1.5s..6s, then gently decays
                float ageScore;
                if (age < EchoMuteRecentMs) ageScore = -1.0f; // hard block
                else if (age < 2000) ageScore = 0.15f;
                else if (age < SoftRecentMs) ageScore = 0.6f - 0.3f * (SoftRecentMs - age) / (SoftRecentMs - 2000f);
                else if (age < 12000) ageScore = 0.6f - (age - SoftRecentMs) / 6000f * 0.2f; // 0.6?0.4
                else ageScore = 0.35f;

                // Intent continuity (intent is typically last client-voice embedding)
                float simIntent = 0f;
                if (intent != null && intent.Length == x.emb.Length)
                    simIntent = AudioUtils.Cosine(intent, x.emb) * 0.4f + 0.6f; // slightly flatter pull toward "just heard"

                // Novelty vs boredom: when bored, novelty weighs more; when not, stability weighs more
                var novel = graph.Novelty(x.emb); // 0..1 (1 = very novel)
                var boredom = graph.Boredom;
                var noveltyTerm = boredom * novel + (1f - boredom) * (1f - novel);
               

                // Cross-modal ROI bias (tiny, gated by freshness)
                float roiBias = 0f;
                if (roiJ != null && joint != null)
                {
                    var aj = joint.ToJoint(Persistence.Modality.Audio, x.emb);
                    var c = AudioUtils.Cosine(aj, roiJ); // ?1..1
                    roiBias = 0.10f * roiFresh * (0.5f + 0.5f * c);
                }

             

                // Echo penalty against the absolute newest unit
                float echoPenalty = 0f;
                if (AudioUtils.Cosine(x.emb, newest.emb) >= EchoNearCos)
                    echoPenalty = 0.25f;

                // Slight preference for shorter units ? smoother stitched speech
                float lenMs = UnitLenMs(x.unit);
                float lenBias = lenMs <= 120 ? 0.08f : (lenMs <= 200 ? 0.04f : -0.02f);

                return 0.45f * ageScore + 0.25f * simIntent + 0.22f * noveltyTerm+roiBias + lenBias - echoPenalty;
            }

            // Rank broadly, then greedy-pick with constraints
            // Score base first
            var scored = pool
                .Select(t => (t, s: ScoreBase(t)))
                .ToList();

            // Apply small nudges for concept:* and flash favorites, if requested
            if (preferConcepts || flashFavBoost > 0f)
            {
                for (int i = 0; i < scored.Count; i++)
                {
                    var (t, s) = scored[i];
                    if (graph.TryGetUnitId(t.unit.TsStartMs, t.unit.TsEndMs, out var uid) &&
                        !string.IsNullOrEmpty(uid))
                    {
                        if (preferConcepts && uid.StartsWith("concept:", StringComparison.Ordinal))
                            s += 0.06f;

                        // NEW: hypotheses get an extra tiny push
                        if (preferConcepts && uid.StartsWith("concept:hypo:", StringComparison.Ordinal))
                            s += 0.04f;

                        if (flashFavBoost > 0f && graph.HasFlashFavorite(uid))
                            s += flashFavBoost;
                    }
                    scored[i] = (t, s);
                }
            }

            // Beam-select after nudges
            var ranked = scored
                .OrderByDescending(z => z.s)
                .Take(BeamWidth)
                .Select(z => z.t)
                .ToList();

            int acc = 0;
            var chosenEmbs = new List<float[]>(16);

            foreach (var cand in ranked)
            {
                var age = Math.Max(0, now - cand.unit.TsEndMs);

                // Hard anti-echo window
                if (age < EchoMuteRecentMs) continue;

                // Diversity: avoid picking back-to-back near-identical embeddings
                if (chosenEmbs.Count > 0 &&
                    AudioUtils.Cosine(chosenEmbs[^1], cand.emb) >= SamePickCos)
                    continue;

                // Light “don’t jam” guard: don’t glue units that overlap within ~120ms
                if (plan.Units.Count > 0)
                {
                    var last = plan.Units[^1];
                    if (Math.Abs(cand.unit.TsStartMs - last.TsEndMs) < 120) continue;
                }
                // --- recently-used hard skip (id-based) ---
                string? candId = null;
                if (graph.TryGetUnitId(cand.unit.TsStartMs, cand.unit.TsEndMs, out var id))
                    candId = id;

                if (!string.IsNullOrEmpty(candId) && Speaking_IsRecentlyUsed(candId))
                    continue; // hard skip: was used very recently

                // --- seam calc (relative-aware) ---
                bool okSeam = true;
                float seamScore = 1f;

                if (plan.Units.Count > 0)
                {
                    var lastPros = plan.Units[^1].Prosody;
                    var p = cand.unit.Prosody;

                    // Relative deltas (guarded)
                    static float rel(float v, float r, float floor) => MathF.Abs(v - r) / MathF.Max(r, floor);

                    // Voicing confidence
                    bool voicedNow = p.PitchHz > 70f, voicedPrev = lastPros.PitchHz > 70f;
                    float voiceConf = (voicedNow && voicedPrev) ? 1f : 0f;

                    // Pitch terms
                    float dpRel = rel(p.PitchHz, lastPros.PitchHz, 60f);
                    float dpAbs = MathF.Abs(p.PitchHz - lastPros.PitchHz) / 120f;
                    float pitchTerm = voiceConf * (0.75f * dpRel + 0.25f * dpAbs);

                    // Energy terms
                    float drRel = rel(p.EnergyRms, lastPros.EnergyRms, 0.012f);
                    float drAbs = MathF.Abs(p.EnergyRms - lastPros.EnergyRms) / 0.08f;
                    float energyTerm = 0.8f * drRel + 0.2f * drAbs;

                    // Loudness drop penalty
                    float drop = MathF.Max(0f, lastPros.EnergyRms - p.EnergyRms);
                    float dropPenalty = (drop / MathF.Max(0.02f, lastPros.EnergyRms)) * 0.18f;

                    // ZCR only when not confidently voiced
                    float dz = MathF.Abs(p.Zcr - lastPros.Zcr);
                    float zcrTerm = (1f - voiceConf) * 0.35f * dz;

                    // Blend
                    float delta = 0.55f * pitchTerm + 0.45f * energyTerm + dropPenalty + zcrTerm;
                    seamScore = 1f - MathF.Min(1f, delta);

                    // Embedding continuity nudge
                    if (chosenEmbs.Count > 0 && cand.emb != null && cand.emb.Length == chosenEmbs[^1].Length)
                    {
                        float cos = AudioUtils.Cosine(chosenEmbs[^1], cand.emb); // -1..1
                        float emb01 = 0.5f * (cos + 1f);                         // 0..1
                        seamScore = 0.7f * seamScore + 0.3f * emb01;
                    }

                    // Base gate
                    okSeam = seamScore >= 0.38f;

                    // --- bigram rescue / nudges (once) ---
                    int prevB = graph.BucketOfAudio(chosenEmbs[^1]);
                    int nextB = graph.BucketOfAudio(cand.emb);
                    float trans = graph.TransitionBias(prevB, nextB); // ~0..0.10

                    seamScore = MathF.Min(1f, seamScore + 0.5f * trans);

                    float lenBias = ((cand.unit.TsEndMs - cand.unit.TsStartMs) < 120) ? -0.03f : 0f;

                    // (See #3 below for Clamp)
                    float rawGate = 0.38f + lenBias - 1.6f * trans;
                    float gate = MathF.Max(0.24f, MathF.Min(0.46f, rawGate));

                    okSeam = seamScore >= gate;
                }

                if (!okSeam) continue;
                // --------------------------------------------------------------

                plan.Units.Add(cand.unit);
                chosenEmbs.Add(cand.emb);
                acc += (int)UnitLenMs(cand.unit);

               
                // small bonus to the base ranking (if you keep a score per candidate)
                if (acc >= desiredMs) break;
            }

            // ---------- ADD THIS: tiny 50ms silence pad if we came up short ----------
            if (acc < desiredMs && plan.Units.Count > 0)
            {
                const int Sr = 16000;
                int zeros = Sr * 50 / 1000;
                var last = plan.Units[^1];
                plan.Units.Add(new AudioUnit
                {
                    TsStartMs = last.TsEndMs,
                    TsEndMs = last.TsEndMs + 50,
                    SampleRate = Sr,
                    Pcm16 = new short[zeros],
                    Prosody = new Prosody(0, 0, 0, 0)
                });
            }
            // ------------------------------------------------------------------------

            // Fallback: pick a mid-recent safe unit if nothing passed constraints
            if (plan.Units.Count == 0 && pool.Count > 0)
            {
                var mid = pool[Math.Max(0, pool.Count - 3)];
                if (now - mid.unit.TsEndMs >= EchoMuteRecentMs) plan.Units.Add(mid.unit);
                else plan.Units.Add(pool[0].unit);
            }
            static bool Speaking_IsRecentlyUsed(string id) => IsRecentlyUsed(id);
            // Record what we picked so subsequent plans can avoid parroting
            var usedIds = new List<string>();
            foreach (var u in plan.Units)
            {
                if (graph.TryGetUnitId(u.TsStartMs, u.TsEndMs, out var uid) && !string.IsNullOrWhiteSpace(uid))
                    usedIds.Add(uid!);
            }
            MarkRecentlyUsed(usedIds);
            return plan;
        }

        private static List<(float[] emb, AudioUnit unit)> GetAudioPool(InMemoryGraph g)
      => g.SnapshotAudioPool(1024);

        public static short[] RenderVOld(SpeakPlan plan, int sr = 16000)
        {
            if (plan == null || plan.Units.Count == 0) return Array.Empty<short>();
            // simple 10ms crossfade between units
            int fade = sr/ 100; // 10ms
            var outF = new List<float>();
            AudioUnit? prev = null;
            foreach (var u in plan.Units)
            {
                var x = AudioUtils.ToFloat(u.Pcm16);
                if (prev == null)
                {
                    outF.AddRange(x);
                }
                else
                {
                    // crossfade last fade samples of outF with first fade of x
                    int n = Math.Min(fade, Math.Min(outF.Count, x.Length));
                    int keep = Math.Max(0, outF.Count - n);
                    var tail = outF.Skip(keep).Take(n).ToArray();
                    outF = outF.Take(keep).ToList();
                    for (int i = 0; i < n; i++)
                    {
                        float a = tail[i] * (1f - i / (float)n);
                        float b = x[i] * (i / (float)n);
                        outF.Add(a + b);
                    }
                    outF.AddRange(x.Skip(n));
                }
                prev = u;
            }
            return AudioUtils.FromFloat(outF.ToArray());
        }
        public static short[] Render(SpeakPlan plan, int sr = 16000)
        {
            if (plan == null || plan.Units.Count == 0) return Array.Empty<short>();

            int fade = Math.Max(1, sr * 25 / 1000); // 25ms
            var outF = new List<float>();

            AudioUnit? prev = null;
            foreach (var u in plan.Units)
            {
                var x = AudioUtils.ToFloat(u.Pcm16);
                if (prev is null) { outF.AddRange(x); prev = u; continue; }

                int n = Math.Min(fade, Math.Min(outF.Count, x.Length));
                int keep = Math.Max(0, outF.Count - n);
                var tail = outF.Skip(keep).Take(n).ToArray();
                outF.RemoveRange(keep, outF.Count - keep);

                for (int i = 0; i < n; i++)
                {
                    // equal-power: a*sqrt(1-t) + b*sqrt(t)
                    float t = (i + 1) / (float)n;
                    float a = tail[i] * MathF.Sqrt(1f - t);
                    float b = x[i] * MathF.Sqrt(t);
                    outF.Add(a + b);
                }
                outF.AddRange(x.Skip(n));
                prev = u;
            }
            return AudioUtils.FromFloat(outF.ToArray());
        }
    }
}