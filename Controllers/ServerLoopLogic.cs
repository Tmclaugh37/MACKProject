using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using MACKDEV.AI;
using Microsoft.AspNetCore.SignalR;
using MACKDEV.AI.Persistence;
using MACKDEV.Controllers;
using MACKDEV.Ingest;
using MACKDEV.Infrastructure;
using static MACKDEV.AI.InMemoryGraph;
namespace MACKDEV
{
    // Keep enum for compatibility with other subsystems
   
    public class SetClientAction
    {
        public string  connectionId { get; set; }
        public long time { get; set; }
        public long isConnect { get; set; }

    }
    public sealed record AudioP(
    int Sid = 0,                  // <-- default keeps existing code compiling
    long T0Ms = 0, int Seq = 0, int Sr = 16000,
    long OffMs = 0, short DurMs = 20, byte[] Pcm16 = null!
);

    public sealed record VideoP(
        int Sid = 0,                  // <-- default keeps existing code compiling
        long T0Ms = 0, int Seq = 0,
        long OffMs = 0, int W = 0, int H = 0, byte[] Jpeg = null!
    );
    public class ServerLoopLogic
    {
        private string? _episodeId;
        // === Playback testing toggle ===
        // When true: send source audio (gated mix) to the client ("ServerVoice").
        // When false: never send source audio to the client (still stage to AI).
        private volatile bool _enableSourcePlaybackToClient = true;
        // Optional convenience setters (call from Hub/UI)
        public void SetSourcePlaybackToClient(bool on) => _enableSourcePlaybackToClient = on;
       
        public bool IsSourcePlaybackToClientEnabled => _enableSourcePlaybackToClient;

        private Action<short[], int>? _onSpeakHandler; // keep a ref so you can unsubscribe on shutdown

        public readonly ConcurrentQueue<SetClientAction> SetClientActions = new();
        private long _lastSentAudioAnchor = long.MinValue;
        private long _lastSentVideoAnchor = long.MinValue;
        private List<string> _connections = new List<string>();
        public long timeLastReportFPS = 0;
        public long time_FPSReportPeriod = 10000;
        public long time_LastLoop = 0;
        public long time_CurrentLoop = 0;
        public long time_LastLoopPeriod = 0;
        private int _t0Map = int.MinValue;
        private int _avSessionId = 1;
        public int AvSessionId => _avSessionId;
        private int _prevSid = 0;
        private long _sidChangedAtMs = 0;
        private List<short> _stageAudBuf = new();
        private long _stageAudBufStartMs = 0;
        private const int StageWindowMs = 240;
        private const int StageSr = 16000; // your scene sr
        private long _lastSpeakLogMs = 0;
        private bool IsCurrentOrGrace(int sid) =>
    sid == _avSessionId || (sid == _prevSid && NowMs() - _sidChangedAtMs <= 1200);

        public List<long> loopTimes = new List<long>();
        private readonly IBatchingMemoryStore _batchedMem; 
        private readonly IMemoryStore _mem;
        private readonly IServiceProvider _sp;
        private readonly ILoggerFactory _loggerFactory;
        private readonly IHubContext<ServerHub> _hub;
        private readonly ILogger<ServerLoopLogic> _log;
        private readonly Cortex _cortex;
        private readonly IHelper _helper;
        private readonly YouTubeStreamer _yt;
        private readonly IGraphStartupBarrier _gate;
        private readonly PredictiveImagination _predict;
        public static readonly AvMuxer _muxer = new();
        private readonly AvStage _stage = new AvStage();
        private ingest _ingest = new ingest("self");
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static long Align20ms(long tsMs) => tsMs - (tsMs % 20);

        public ServerLoopLogic(PredictiveImagination predict, Cortex cortex, IGraphStartupBarrier gate,    IHubContext<ServerHub> hub,    ILogger<ServerLoopLogic> log,    IHelper _helper, IServiceProvider sp,    ILoggerFactory loggerFactory,    IBatchingMemoryStore batchedMem,    IMemoryStore mem)
        {
            _predict = predict;
            _gate = gate;
            this._batchedMem = batchedMem;
            this._mem = mem;
            _hub = hub;
            this._helper = _helper;
            _log = log; _cortex = cortex ?? throw new ArgumentNullException(nameof(cortex));
            _sp = sp;
            _loggerFactory = loggerFactory;
            _yt = new YouTubeStreamer(
                _sp,
                _loggerFactory.CreateLogger<YouTubeStreamer>(),
                pushAudio: p => IngestAudioLean(p with { Sid = _avSessionId }, source: "youtube"),
                pushVideo: p => IngestVideoLean(p with { Sid = _avSessionId }, source: "youtube"),
                fetchAudio16k: async (url, ct) => {
                    using var scope = _sp.CreateScope();
                    var f = scope.ServiceProvider.GetRequiredService<IYouTubeAssetFetcher>();
                    return await f.GetAudioPcm16kAsync(url, ct);
                },
                fetchKeyframes: async (url, ct) => {
                    using var scope = _sp.CreateScope();
                    var f = scope.ServiceProvider.GetRequiredService<IYouTubeAssetFetcher>();
                    return await f.GetKeyframesAsync(url, ct);
                },
                fetchTranscript: async (url, ct) => {
                    using var scope = _sp.CreateScope();
                    var f = scope.ServiceProvider.GetRequiredService<IYouTubeAssetFetcher>();
                    return await f.GetTranscriptAsync(url, ct);
                }
            );
        }

        public async Task Init(CancellationToken ct)
        {
            await _gate.WhenReady;
            _cortex.AttachStage(_stage);
            _muxer.OnSceneAudioFrame += frame =>
            {
               // _log.LogInformation($"[SCENE] sr={frame.SampleRate} off={frame.OffsetMs} len={frame.Pcm16?.Length}");
                _ = Task.Run(async () =>
                {
                    // Use the muxer's absolute client timeline to keep A/V aligned
                    // keep scene memory if you want; it's not used by perception
                    var av = new AvAudio(frame.SampleRate, frame.OffsetMs, frame.Pcm16);
                    var units = AudioUnitizer.Segment(av);
                    foreach (var u in units)
                    {
                        var emb = AudioEmbedV2.Compute(u.Pcm16 ?? Array.Empty<short>(), u.SampleRate);
                        await _batchedMem.EnqueueAsync(
                            MemRows.AudioUnit(u, emb, source: "cortex", sourceRef: "scene")
                                 .WithRetention(0.4f, MemoryFlags.UnitAudio),
                            CancellationToken.None);
                    }
                    if (_stageAudBuf.Count == 0) _stageAudBufStartMs = frame.OffsetMs;

                    // append new 20ms slice
                    _stageAudBuf.AddRange(frame.Pcm16);

                    // trim to rolling ~240ms
                    int maxSamples = StageSr * StageWindowMs / 1000;
                    if (_stageAudBuf.Count > maxSamples)
                    {
                        int drop = _stageAudBuf.Count - maxSamples;
                        _stageAudBuf.RemoveRange(0, drop);
                        _stageAudBufStartMs += (long)Math.Round(1000.0 * drop / StageSr);
                    }

                    // IMPORTANT: stage the entire window
                    _stage.StageAudio(new AvAudio(StageSr, _stageAudBufStartMs, _stageAudBuf.ToArray()));
                });
            };
            // Subscribe ONCE (don’t put this inside a per-tick loop)
            _onSpeakHandler = (pcm16, sr) =>
            {
                var nowMs = NowMs();
                if (nowMs - _lastSpeakLogMs > 600)
                {
                    _log.LogDebug("SPEAKING");
                    _lastSpeakLogMs = nowMs;
                }
                var nowSec = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
                var sid = AvSessionId;

                var payload = new { Pcm16 = pcm16, SampleRate = sr, Time = nowSec, Speaker = "AI", sid };
                _ = _hub.Clients.All.SendAsync("ServerVoiceAI", payload);

                Task.Run(() => {
                    var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                    var embSelf = AudioEmbedV2.Compute(pcm16, sr);
                    _cortex.UpdateSelfSignature(embSelf);
                    _muxer.IngestAudioScene(now, SplitInto20ms(sr, now, pcm16));
                });
            };
            _cortex.OnSpeak += _onSpeakHandler;


            _cortex.OnNeuroTelemetry += mt =>
            {
                // Ship a compact JSON to the web client
                _ = _hub.Clients.All.SendAsync("MindTelemetry", new
                {
                    ts = mt.TsMs,
                    attention = mt.Attention01,
                    surprise = mt.Surprise01,
                    curiosity = mt.Curiosity01,
                    eyesOpen = mt.EyesOpen01,
                    earsOpen = mt.EarsOpen01,
                    meanActivity = mt.MeanActivity01,
                    ambientRms = mt.AmbientRms,
                    yieldClient = mt.YieldRateClient,
                    selfTalking = mt.SelfTalking,
                    dreamMode = mt.DreamMode,
                    lastUserVoiceAgoMs = mt.LastUserVoiceAgoMs,
                    afford = mt.AffordTags,
                    intent16 = mt.Intent16,
                    joint16 = mt.NewestJoint16
                });
            };

            await _cortex.WarmStartInventoryAsync(NowMs(), ct);
            // Try restore previous active mind snapshot (after warm seed so nodes exist)
   
            _yt.Start(); // Start only after the graph is restored
        }
      
        public void Dispose()
        {
            if (_onSpeakHandler != null)
                _cortex.OnSpeak -= _onSpeakHandler;
        }
        public async Task Loop(CancellationToken ct)
        {
            if (!_gate.IsReady) return;
            await _cortex.WarmStartInventoryAsync(NowMs(), ct);
            if (!_gate.IsReady) return;
            FPSTrack();
            var now = NowMs();

            _helper.RunSafeTryFire("cortex.loop", minIntervalMs: 20, work: async ct2 =>
            {
                await _cortex.Loop(ct2);
            }, ct);

            _helper.RunSafeTryFire("playback.drain.audio", minIntervalMs: 20, work: async ct2 =>
            {
                const int MaxFrames = 3;
                List<short> pcm = null;
                int frames = 0;

                while (frames < MaxFrames)
                {
                    var next = _muxer.NextAudioAfter(_lastSentAudioAnchor);
                    if (next is null) break;
                    _lastSentAudioAnchor = next.AnchorMs;
                    var a = next.Audio;
                    pcm ??= new List<short>(a.Pcm16.Length * MaxFrames);
                    pcm.AddRange(a.Pcm16);
                    frames++;
                }

                if (frames > 0)
                {
                    var outPcm = pcm.ToArray();

                    // ❌ REMOVE this (AI already hears scene via OnSceneAudioFrame)
                    // _stage.StageAudio(new AvAudio(16000, _lastSentAudioAnchor, outPcm));

                    // ✅ Only emit to web client if playback testing is enabled
                    if (_enableSourcePlaybackToClient)
                    {
                        await _hub.Clients.All.SendAsync("ServerVoice", new
                        {
                            sid = AvSessionId,
                            Pcm16 = outPcm,
                            SampleRate = 16000,
                            Time = _lastSentAudioAnchor / 1000.0
                        }, ct2);
                    }
                }
            }, ct);

            _helper.RunSafeTryFire("playback.drain.video", minIntervalMs: 100, work: async ct2 =>
            {
                {
                    PublishedVideo? latest = null;
                    while (true)
                    {
                        var next = _muxer.NextVideoAfter(_lastSentVideoAnchor);
                        if (next is null) break;
                        _lastSentVideoAnchor = next.AnchorMs;
                        latest = next;
                    }
                    if (latest is null) return;
                    var v = latest.Video;
                    var videoPts = v.OffsetMs;
                    _stage.StageVideo(new AvVideo(v.Width, v.Height, v.OffsetMs, v.Jpeg));
                    await _hub.Clients.All.SendAsync("obVisionFrames", new[] {
    new { sid = AvSessionId, Jpeg = v.Jpeg, Width = v.Width, Height = v.Height, OffsetMs = v.OffsetMs }
}, ct2);
                }
            }, ct);

            _helper.RunSafeTryFire("playback.drain.clientaction", minIntervalMs: 70, work: async ct2 =>
            {

                while (SetClientActions.TryDequeue(out var result))
                {
                    if (result.isConnect == 1)
                    {
                        if (_connections.Any(u => u == result.connectionId))
                            _connections = _connections.Where(u => u != result.connectionId).ToList();

                        _connections.Add(result.connectionId);
                        ResetAvSession(); // rolls SID, clears muxer
                    }
                    else
                    {
                        _connections = _connections.Where(u => u != result.connectionId).ToList();

                        // Only fall back when *no* clients remain
                        if (_connections.Count == 0)
                            SetIngestState("youtube");
                    }
                }
            }, ct);

        }
        public void IngestAudioLean(AudioP p, string source)
        {
            if (!IsCurrentOrGrace(p.Sid))
                p = p with { Sid = _avSessionId }; // don’t drop legacy/stale senders

            var sliceAll = new AudioSlice(p.Sr, AvMuxer.BytesToInt16(p.Pcm16), p.OffMs, p.DurMs);
            _muxer.IngestAudioScene(p.T0Ms, new[] { sliceAll });

            var selected = _ingest.source;
            if (source.Equals(selected, StringComparison.OrdinalIgnoreCase) ||
                (selected == "youtube" && source == "client"))
            {
                _muxer.IngestAudio(p.T0Ms, new[] { sliceAll });
            }
        }




        //  public void IngestVideoLean(VideoP p, string source)
        //  {
        //  if (p.Sid != _avSessionId) return;  // <-- fence
        //if (source != _ingest.source) return;

        //     var vf = new VideoFrame(p.Jpeg, p.W, p.H, p.OffMs);
        //   _muxer.IngestVideo(p.T0Ms, vf);
        // }

        public void IngestVideoLean(VideoP p, string source)
        {
            if (!IsCurrentOrGrace(p.Sid))
                p = p with { Sid = _avSessionId };

            if (!source.Equals(_ingest.source, StringComparison.OrdinalIgnoreCase)) return;
            var vf = new VideoFrame(p.Jpeg, p.W, p.H, p.OffMs);
            _muxer.IngestVideo(p.T0Ms, vf);

             // Fire-and-forget: attempt ROI memories (safe no-op if no ROIs)
            try
            {
                using var scope = _sp.CreateScope();
                var mem   = scope.ServiceProvider.GetRequiredService<IMemoryStore>();
                var ocr   = scope.ServiceProvider.GetRequiredService<IOcr>();
                var imgEm = scope.ServiceProvider.GetRequiredService<IImageEmbedder>();
                var hashW = scope.ServiceProvider.GetRequiredService<IRoiHashWriter>();
                var graph = scope.ServiceProvider.GetRequiredService<InMemoryGraph>();
                var tsMs  = checked(p.T0Ms + p.OffMs);
                _ = Task.Run(() => VisionPatch.SaveRoiImageMemoriesAsync(graph, mem, imgEm, ocr, hashW, vf.Jpeg, tsMs, CancellationToken.None));
            }
            catch { /* non-fatal: ROI save is best-effort */ }
        }


        public void SkipYouTube() => _yt.RequestSkip();
        private readonly object _sidLock = new();

        public void ResetAvSession()
        {
            _episodeId = $"episode:{DateTimeOffset.UtcNow:yyyyMMdd-HHmmss}-{_avSessionId}";
            EpisodeIdProvider.Set(_episodeId); // <— ADD THIS
            _ = _sp.GetRequiredService<IBatchingEdgeStore>()
                   .UpsertNodeAsync(_episodeId, "episode", NowMs(), usesDelta: 0);
            lock (_sidLock)
            {
                _muxer.Reset();
                _lastSentAudioAnchor = long.MinValue;
                _lastSentVideoAnchor = long.MinValue;

                _prevSid = _avSessionId;
                _avSessionId = unchecked(_avSessionId + 1);
                _sidChangedAtMs = NowMs();
            }

            _ = _hub.Clients.All.SendAsync("AvReset", new { sid = _avSessionId });
            ResetAudioBuckets("newSession");
        }
        public void SetClient(string connectionId,byte isConnected)
        {
            SetClientActions.Enqueue(new SetClientAction() {time=NowMs(),connectionId= connectionId,isConnect= isConnected });
            
        }
        public void SetIngestState(string state = "")
        {
            var prev = _ingest.source;
            if (string.IsNullOrWhiteSpace(state)) state = prev;
            if (state.Equals("self", StringComparison.OrdinalIgnoreCase)) state = "client";

            var changed = !string.Equals(prev, state, StringComparison.OrdinalIgnoreCase);
            _ingest = new ingest(state);

            if (changed) ResetAvSession(); // keeps muxer/sids clean

            // Pause/cancel YT when leaving youtube; unpause when entering.
            bool toYoutube = state.Equals("youtube", StringComparison.OrdinalIgnoreCase);
            _yt.SetPaused(!toYoutube);
            if (!toYoutube) _yt.StopCurrent();  // <-- immediate stop so client takes over cleanly

         
            _log.LogInformation("INGEST -> {state}", state);
        }


        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static long NowMs() => (long)(DateTime.UtcNow - new DateTime(1970, 1, 1)).TotalMilliseconds;
        public void FPSTrack()
        {
            var now = NowMs();
            //FPS TRACKING
            {
                time_LastLoop = time_CurrentLoop;
                time_CurrentLoop = now;
                time_LastLoopPeriod = time_CurrentLoop - time_LastLoop;
                loopTimes.Add(time_LastLoopPeriod);
                if (loopTimes.Sum(u => u) > time_FPSReportPeriod)
                {
                    var loops = loopTimes.Count();
                    var time = loopTimes.Sum(u => u);
                    var fps = (((double)(loops * 1000) / (double)time));
                    var max = loopTimes.Max();
                    var min = loopTimes.Min();
                    _log.LogInformation($"[FPS](FPS_AVG:{fps:00.0} MAX_LOOP:{max:D6} MIN_LOOP:{min:D6})");
                    loopTimes = new List<long>();
                }
            }
        }

        static IEnumerable<AudioSlice> SplitInto20ms(int sr, long t0, short[] pcm)
        {
            const int ms = 20; int ns = sr * ms / 1000;
            if (ns <= 0) yield break;
            long off = 0;
            for (int i = 0; i + ns <= pcm.Length; i += ns)
            {
                var frame = new short[ns];
                Array.Copy(pcm, i, frame, 0, ns);
                yield return new AudioSlice(sr, frame, off, ms);
                off += ms;
            }
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void ResetAudioBuckets(string reason)
        {
            try
            {
                _cortex.ResetAudioBucketChain();
                _log.LogDebug("[AUDIO BUCKETS] chain reset ({reason})");
            }
            catch (Exception ex)
            {
                _log.LogDebug(ex, "ResetAudioBucketChain not wired (add passthrough on Cortex).");
            }
        }
    } 

}
