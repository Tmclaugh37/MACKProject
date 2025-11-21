// File: Ingest/YouTubeIngestor.cs
using System.Collections.Concurrent;
using System.Data;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using Microsoft.Data.SqlClient;
using Microsoft.EntityFrameworkCore;
using MACKDEV.AI.Persistence;
using System.Globalization;
using System.Text.RegularExpressions;
using System.Text;
using static MACKDEV.Ingest.VttParsing;
namespace MACKDEV.Ingest
{
    public sealed class YouTubeStreamer : IAsyncDisposable
    {
        // --- DI & plumbing ---
        private readonly IServiceProvider _sp;
        private readonly ILogger<YouTubeStreamer> _log;

        // Push targets (ServerLoopLogic → IngestAudioLean/IngestVideoLean
        private readonly Action<AudioP> _pushAudio;
        private readonly Action<VideoP> _pushVideo;

        // Fetchers you already have — pass them in (or swap to your existing methods)
        private readonly Func<string, CancellationToken, Task<byte[]?>> _fetchAudio16k;
        private readonly Func<string, CancellationToken, Task<System.Collections.Generic.List<(byte[] Jpeg, long TsMs)>?>> _fetchKeyframes;
        private readonly Func<string, CancellationToken, Task<System.Collections.Generic.List<(string text, long t0, long t1)>?>> _fetchTranscript;

        // --- State ---
        private readonly ConcurrentQueue<string> _queue = new();
        private readonly ConcurrentDictionary<string, long> _claims = new();
        private readonly CancellationTokenSource _cts = new();
        private int _workerRunning;
        private int _housekeepingRunning;
        private volatile int _paused = 1;    // default paused until SetPaused(false)
        private long _lastClaimAttemptMs = 0;
        private bool _embedAtSource = true;  // keep your existing behavior

        public YouTubeStreamer(
            IServiceProvider sp,
            ILogger<YouTubeStreamer> log,
            Action<AudioP> pushAudio,
            Action<VideoP> pushVideo,
            Func<string, CancellationToken, Task<byte[]?>> fetchAudio16k,
            Func<string, CancellationToken, Task<System.Collections.Generic.List<(byte[] Jpeg, long TsMs)>?>> fetchKeyframes,
            Func<string, CancellationToken, Task<System.Collections.Generic.List<(string text, long t0, long t1)>?>> fetchTranscript)
        {
            _sp = sp; _log = log;
            _pushAudio = pushAudio; _pushVideo = pushVideo;
            _fetchAudio16k = fetchAudio16k; _fetchKeyframes = fetchKeyframes; _fetchTranscript = fetchTranscript;
        }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static long NowMs() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        public void StopCurrent()
        {
            lock (_playLock)
            {
                try { _currentPlayCts?.Cancel(); } catch { /* ignore */ }
                _currentPlayTask = null;
                _currentPlayCts = null;
            }
        }
        public void SetPaused(bool paused)
        {
            Volatile.Write(ref _paused, paused ? 1 : 0);
            if (!paused) StartHousekeeping();
            // If we're pausing (e.g., switching to client), also stop any in-flight playback.
            if (paused) StopCurrent();
        }
        public void Enqueue(string url)
        {
            if (string.IsNullOrWhiteSpace(url)) return;
            _queue.Enqueue(url);
            StartWorker();
        }
        public void Start()
        {
            StartHousekeeping();
        }
        private void StartHousekeeping()
        {
            if (Interlocked.CompareExchange(ref _housekeepingRunning, 1, 0) != 0) return;
            _ = Task.Run(HousekeepingLoopAsync);
        }
        private async Task HousekeepingLoopAsync()
        {
            _log.LogInformation("YT-HOUSEKEEP: started");
            var ct = _cts.Token;
            try
            {
                while (!ct.IsCancellationRequested)
                {
                    bool isPaused = Volatile.Read(ref _paused) != 0;

                    if (!isPaused)
                    {
                        long now = NowMs();
                        if (_queue.IsEmpty && now - _lastClaimAttemptMs > 5000)
                        {
                            _lastClaimAttemptMs = now;
                            try { await TryClaimAndEnqueueNextYtAsync(ct); }
                            catch (Exception ex) { _log.LogError(ex, "YT-HOUSEKEEP: claim attempt crashed"); }
                        }

                        if (!_queue.IsEmpty) StartWorker();
                    }

                    await Task.Delay(500, ct);
                }
            }
            catch (OperationCanceledException) { /* normal */ }
            finally { Volatile.Write(ref _housekeepingRunning, 0); }
        }
        private void StartWorker()
        {
            if (Interlocked.CompareExchange(ref _workerRunning, 1, 0) != 0) return;
            _ = Task.Run(YouTubeIngestLoopAsync);
        }
        private async Task TryClaimAndEnqueueNextYtAsync(CancellationToken ct)
        {
            await using var scope = _sp.CreateAsyncScope();
            var ctx = scope.ServiceProvider.GetRequiredService<MACKAINeuronContext>();
            await using var conn = (SqlConnection)ctx.Database.GetDbConnection();
            if (conn.State != ConnectionState.Open) await conn.OpenAsync(ct);

            string dbName = conn.Database;

            await using var tx = await conn.BeginTransactionAsync(ct);
            try
            {
                // 1) Count unprocessed
                int c0;
                await using (var chk = conn.CreateCommand())
                {
                    chk.Transaction = (SqlTransaction)tx;
                    chk.CommandText = "SELECT COUNT(*) FROM dbo.tblYt WITH (READPAST) WHERE isProcessed=0;";
                    c0 = Convert.ToInt32(await chk.ExecuteScalarAsync(ct));
                    _log.LogInformation("YT-QUEUE: unprocessed={C0} on DB={Db}", c0, dbName);
                }

                // 2) Revive stuck (2 -> 0 if older than 30 min)
                if (c0 == 0)
                {
                    await using var revive = conn.CreateCommand();
                    revive.Transaction = (SqlTransaction)tx;
                    revive.CommandText = @"UPDATE dbo.tblYt SET isProcessed = 0 WHERE isProcessed = 2 AND DATEDIFF(minute, dteCreated, GETDATE()) > 30;";
                    int revived = await revive.ExecuteNonQueryAsync(ct);
                    if (revived > 0) _log.LogWarning("YT-QUEUE: revived {Revived} stuck rows (set 2->0).", revived);

                    await using var chk2 = conn.CreateCommand();
                    chk2.Transaction = (SqlTransaction)tx;
                    chk2.CommandText = "SELECT COUNT(*) FROM dbo.tblYt WITH (READPAST) WHERE isProcessed=0;";
                    c0 = Convert.ToInt32(await chk2.ExecuteScalarAsync(ct));
                    _log.LogInformation("YT-QUEUE: after revive, unprocessed={C0}.", c0);
                }

                // 3) Claim the next unprocessed (mark 2 and return id/url)
                long? id = null; string? url = null;
                await using (var cmd = conn.CreateCommand())
                {
                    cmd.Transaction = (SqlTransaction)tx;
                    cmd.CommandText = @";WITH cte AS (
  SELECT TOP (1) intYtID, txtLink,isProcessed
  FROM dbo.tblYt WITH (ROWLOCK, READPAST, UPDLOCK)
  WHERE isProcessed = 0
  ORDER BY NEWID()
)
UPDATE cte
   SET isProcessed = 2
OUTPUT inserted.intYtID, inserted.txtLink;";
                    await using var r = await cmd.ExecuteReaderAsync(ct);
                    if (await r.ReadAsync(ct)) { id = r.GetInt64(0); url = r.GetString(1); }
                }

                await tx.CommitAsync(ct);

                if (id.HasValue && !string.IsNullOrWhiteSpace(url))
                {
                    _claims[url] = id.Value;
                    _queue.Enqueue(url);
                    _log.LogInformation("YT-QUEUE: claimed #{Id} -> {Url}. QueueCount={Q}", id.Value, url, _queue.Count);
                }
                else
                {
                    _log.LogInformation("YT-QUEUE: nothing to claim on DB={Db} (no rows with isProcessed=0).", dbName);
                }
            }
            catch (Exception ex)
            {
                try { await tx.RollbackAsync(ct); } catch { }
                _log.LogError(ex, "YT-QUEUE: claim failed.");
            }
        }
        private async Task MarkProcessedAsync(string url, bool ok, CancellationToken ct)
        {
            if (!_claims.TryRemove(url, out var id)) return;
            await using var scope = _sp.CreateAsyncScope();
            var ctx = scope.ServiceProvider.GetRequiredService<MACKAINeuronContext>();
            await using var conn = (SqlConnection)ctx.Database.GetDbConnection();
            if (conn.State != ConnectionState.Open) await conn.OpenAsync(ct);

            await using var cmd = conn.CreateCommand();
            cmd.CommandText = ok
                ? "UPDATE dbo.tblYt SET isProcessed=1 WHERE intYtID=@id;"
                : "UPDATE dbo.tblYt SET isProcessed=0 WHERE intYtID=@id;";
            cmd.Parameters.Add(new SqlParameter("@id", SqlDbType.BigInt) { Value = id });
            await cmd.ExecuteNonQueryAsync(ct);
        }
        private async Task YouTubeIngestLoopAsync()
        {
            _log.LogInformation("YT-WORKER: started");
            var ct = _cts.Token;
            try
            {
                while (!ct.IsCancellationRequested)
                {
                    if (!_queue.TryDequeue(out var url))
                    {
                        Interlocked.Exchange(ref _workerRunning, 0);
                        return; // exit; housekeeping will restart us when new work arrives
                    }
                    bool ok = false;
                    var swUrl = Stopwatch.StartNew();
                    _log.LogInformation("YT: BEGIN {Url}", url);
                    try
                    {
                        // 1) Fetch assets (plug in your existing helpers)
                        byte[]? audio16k = await Retry(url, c => _fetchAudio16k(url, c), ct, "audio");
                        var frames = await Retry(url, c => _fetchKeyframes(url, c), ct, "keyframes")
                                     ?? new System.Collections.Generic.List<(byte[] Jpeg, long TsMs)>();
                        var transcript = await Retry(url, c => _fetchTranscript(url, c), ct, "transcript")
                                        ?? new System.Collections.Generic.List<(string text, long t0, long t1)>();

                        _log.LogInformation("YT: FETCHED {Url} | audio={AudioBytes}B | frames={Frames} | transcriptChunks={Tx}",
                            url, audio16k?.Length ?? 0, frames.Count, transcript.Count);
                        if (_embedAtSource)
                        {
                            lock (_playLock)
                            {
                                _currentPlayCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                                _currentPlayTask = PublishAsLiveAsync(url, audio16k, frames, _currentPlayCts.Token);
                            }
                            await _currentPlayTask; // play to completion unless a handoff cancels it
                        }
                        else
                        {
                            // optional: put raw into a different router if you keep that path
                        }
                        ok = true;
                    }
                    catch (Exception ex)
                    {
                        _log.LogError(ex, "YT: FAILED {Url}");
                    }
                    finally
                    {
                        swUrl.Stop();
                        await MarkProcessedAsync(url, ok, ct);
                        _log.LogInformation("YT: END {Url} ok={Ok} durMs={Ms}", url, ok, swUrl.ElapsedMilliseconds);
                    }
                }
            }
            catch (OperationCanceledException) { /* normal */ }
            finally { Interlocked.Exchange(ref _workerRunning, 0); }
        }
        private CancellationTokenSource? _currentPlayCts;
        private Task? _currentPlayTask;
        private readonly object _playLock = new();
        private sealed record Prepared(string Url,byte[]? Audio,List<(byte[] Jpeg, long TsMs)> Frames,List<(string text, long t0, long t1)> Transcript);
        private Prepared? _prefetched;
        private Task? _prefetchTask;
        private readonly object _prefetchLock = new();
        private volatile bool _handoffWhenReady;
        private async Task<Prepared?> PrefetchOneAsync(CancellationToken ct)
        {
            // Claim next (reuse your DB claim method)
            string? url = null;
            await TryClaimAndEnqueueNextYtAsync(ct);     // fills _queue
            if (!_queue.TryDequeue(out url) || string.IsNullOrWhiteSpace(url)) return null;

            // Fetch assets (same logic you have in YouTubeIngestLoopAsync)
            var audio16k = await Retry(url, c => _fetchAudio16k(url, c), ct, "audio");
            var frames = await Retry(url, c => _fetchKeyframes(url, c), ct, "keyframes") ?? new();
            var tx = await Retry(url, c => _fetchTranscript(url, c), ct, "transcript") ?? new();

            return new Prepared(url, audio16k, frames, tx);
        }
        private void EnsurePrefetchRunning()
        {
            lock (_prefetchLock)
            {
                if (_prefetchTask is { IsCompleted: false }) return;
                _prefetchTask = Task.Run(async () =>
                {
                    var ct = _cts.Token;
                    try
                    {
                        while (!ct.IsCancellationRequested)
                        {
                            if (Volatile.Read(ref _paused) != 0) { await Task.Delay(300, ct); continue; }
                            if (_prefetched == null)
                            {
                                _prefetched = await PrefetchOneAsync(ct);
                                // if still null, back off a bit
                                if (_prefetched == null) await Task.Delay(500, ct);
                            }
                            else
                            {
                                await Task.Delay(500, ct);
                            }

                            // if user asked to skip and we have a prepared item: do the handoff now
                            if (_handoffWhenReady && _prefetched != null)
                            {
                                await HandoffToPreparedAsync(_prefetched, ct);
                                _prefetched = null;
                                _handoffWhenReady = false;
                                // after handoff, continue prefetching the next one
                            }
                        }
                    }
                    catch (OperationCanceledException) { /* normal */ }
                });
            }
        }
        private async Task HandoffToPreparedAsync(Prepared p, CancellationToken outerCt)
        {
            var newCts = CancellationTokenSource.CreateLinkedTokenSource(outerCt);
            Task? newTask;
            CancellationTokenSource? oldCts;
            Task? oldTask;

            lock (_playLock)
            {
                // Start the new one immediately
                newTask = PublishAsLiveAsync(p.Url, p.Audio, p.Frames, newCts.Token);
                // Swap current references
                oldCts = _currentPlayCts;
                oldTask = _currentPlayTask;
                _currentPlayCts = newCts;
                _currentPlayTask = newTask;
            }

            // tiny overlap (prevents gaps if cancel lands between audio frames)
            _ = Task.Run(async () =>
            {
                try
                {
                    await Task.Delay(200, outerCt);
                    oldCts?.Cancel();
                }
                catch { /* ignored */ }
            });

            // mark DB processed when the new one completes
            _ = Task.Run(async () =>
            {
                var ok = true;
                try { await newTask!; }
                catch { ok = false; }
                finally { await MarkProcessedAsync(p.Url, ok, outerCt); }
            });
        }
        public void RequestSkip()
        {
            _handoffWhenReady = true;
            EnsurePrefetchRunning(); // make sure prefetcher is active
        }
        private async Task PublishAsLiveAsync(string url,byte[]? audio16kMono,List<(byte[] Jpeg, long TsMs)> keyframes,CancellationToken ct)
        {
            long t0 = NowMs();

            Task audioTask = Task.CompletedTask;
            if (audio16kMono is { Length: > 0 })
            {
                audioTask = Task.Run(async () =>
                {
                    var shorts = new short[audio16kMono.Length / 2];
                    Buffer.BlockCopy(audio16kMono, 0, shorts, 0, audio16kMono.Length);

                    const int sr = 16000;
                    const int samplesPerFrame = 320; // 20ms @ 16k
                    int totalFrames = shorts.Length / samplesPerFrame;

                    for (int f = 0; f < totalFrames; f++)
                    {
                        ct.ThrowIfCancellationRequested();

                        long offMs = f * 20L;
                        long target = t0 + offMs;
                        long sleep = target - NowMs();
                        if (sleep > 0) await Task.Delay((int)sleep, ct);

                        var bytes = new byte[samplesPerFrame * 2];
                        Buffer.BlockCopy(shorts, f * samplesPerFrame * 2, bytes, 0, bytes.Length);

                        _pushAudio(new AudioP(
                            T0Ms: t0, Seq: f, Sr: sr, OffMs: offMs, DurMs: 20, Pcm16: bytes));
                    }
                }, ct);
            }

            Task videoTask = Task.Run(async () =>
            {
                for (int i = 0; i < keyframes.Count; i++)
                {
                    ct.ThrowIfCancellationRequested();
                    var (jpeg, tsMs) = keyframes[i];
                    long off = Math.Max(0, tsMs);

                    long target = t0 + off;
                    long sleep = target - NowMs();
                    if (sleep > 0) await Task.Delay((int)sleep, ct);

                    _pushVideo(new VideoP(T0Ms: t0, Seq: i, OffMs: off, W: 0, H: 0, Jpeg: jpeg));
                }
            }, ct);

            await Task.WhenAll(audioTask, videoTask);
        }
        private static readonly int[] _retryDelays = new[] { 1000, 2500, 5000, 9000 };
        private async Task<T?> Retry<T>(string url, Func<CancellationToken, Task<T>> op, CancellationToken ct, string what)
        {
            for (int i = 0; i < _retryDelays.Length; i++)
            {
                try { return await op(ct).ConfigureAwait(false); }
                catch (Exception ex) when (!ct.IsCancellationRequested)
                {
                    bool is403 = ex.Message.Contains("403") || ex.Message.Contains("Forbidden", StringComparison.OrdinalIgnoreCase);
                    _log.LogWarning(ex, "YT fetch {What} failed for {Url} (attempt {Attempt}/{Total}){Hint}", what, url, i + 1, _retryDelays.Length, is403 ? " [403]" : "");
                    if (i == _retryDelays.Length - 1) throw;
                    int delay = _retryDelays[i];
                    int jitter = (int)(delay * 0.2);
                    await Task.Delay(delay + Random.Shared.Next(-jitter, jitter + 1), ct);
                }
            }
            return default;
        }
        public async ValueTask DisposeAsync()
        {
            try { _cts.Cancel(); } catch { }
            _cts.Dispose();
            await Task.CompletedTask;
        }
    }
}



namespace MACKDEV.Ingest
{
    public interface IYouTubeAssetFetcher
    {
        Task<byte[]?> GetAudioPcm16kAsync(string url, CancellationToken ct);
        Task<List<(byte[] Jpeg, long TsMs)>?> GetKeyframesAsync(string url, CancellationToken ct);
        Task<List<(string text, long t0, long t1)>?> GetTranscriptAsync(string url, CancellationToken ct);
    }
    public sealed class YourYouTubeAssetFetcherImplementation : IYouTubeAssetFetcher
    {
        private readonly ILogger<YourYouTubeAssetFetcherImplementation> _log;
        private readonly string _ytDlpPath;
        private readonly string _ffmpegPath;
        private readonly string _ffprobePath;
        private readonly string? _cookiesTxtPath;
        private readonly string? _cookiesFromBrowser;
        private const string UA =
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " +
            "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36";

        public YourYouTubeAssetFetcherImplementation(
            ILogger<YourYouTubeAssetFetcherImplementation> logger,
            string ytDlpPath,
            string ffmpegPath,
            string? ffprobePath = null,
            string? cookiesTxtPath = null,
            string? cookiesFromBrowser = null)
        {
            _log = logger;
            _ytDlpPath = ytDlpPath ?? throw new ArgumentNullException(nameof(ytDlpPath));
            _ffmpegPath = ffmpegPath ?? throw new ArgumentNullException(nameof(ffmpegPath));
            _ffprobePath = string.IsNullOrWhiteSpace(ffprobePath) ? ffmpegPath /* ffprobe often colocated */ : ffprobePath;
            _cookiesTxtPath = string.IsNullOrWhiteSpace(cookiesTxtPath) ? null : cookiesTxtPath;
            _cookiesFromBrowser = string.IsNullOrWhiteSpace(cookiesFromBrowser) ? null : cookiesFromBrowser;
        }
        public async Task<byte[]?> GetAudioPcm16kAsync(string url, CancellationToken ct)
        {
            var temp = MakeTempDir("yt_audio");
            string id = Guid.NewGuid().ToString("N");
            string mediaPath = Path.Combine(temp, $"{id}.m4a"); // yt-dlp out
            try
            {
                await DownloadBestAsync(url, mediaPath, audioOnly: true, ct);
                var psi = new ProcessStartInfo
                {
                    FileName = _ffmpegPath,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                };
                psi.ArgumentList.Add("-nostdin");
                psi.ArgumentList.Add("-hide_banner");
                psi.ArgumentList.Add("-loglevel"); psi.ArgumentList.Add("error");
                psi.ArgumentList.Add("-y");
                psi.ArgumentList.Add("-i"); psi.ArgumentList.Add(mediaPath);
                psi.ArgumentList.Add("-vn");
                psi.ArgumentList.Add("-ac"); psi.ArgumentList.Add("1");
                psi.ArgumentList.Add("-ar"); psi.ArgumentList.Add("16000");
                psi.ArgumentList.Add("-f"); psi.ArgumentList.Add("s16le");
                psi.ArgumentList.Add("pipe:1");
                _log.LogInformation("ffmpeg: {exe} -i {in} -> s16le 16k mono", _ffmpegPath, mediaPath);
                using var p = Process.Start(psi)!;
                using var ms = new MemoryStream(capacity: 4 * 1024 * 1024);
                await p.StandardOutput.BaseStream.CopyToAsync(ms, ct);
                string stderr = await p.StandardError.ReadToEndAsync();
                await p.WaitForExitAsync(ct);
                if (p.ExitCode != 0)
                {
                    _log.LogWarning("ffmpeg failed (code {code})\n{err}", p.ExitCode, stderr);
                    return Array.Empty<byte>();
                }
                return ms.ToArray();
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex)
            {
                _log.LogWarning(ex, "GetAudioPcm16kAsync failed; returning empty.");
                return Array.Empty<byte>();
            }
            finally
            {
                SafeDelete(mediaPath);
                SafeDeleteDir(temp);
            }
        }
        public async Task<List<(byte[] Jpeg, long TsMs)>?> GetKeyframesAsync(string url, CancellationToken ct)
        {
            var temp = MakeTempDir("yt_video");
            string id = Guid.NewGuid().ToString("N");
            string mediaPath = Path.Combine(temp, $"{id}.mp4"); // fetch full video
            try
            {
                await DownloadBestAsync(url, mediaPath, audioOnly: false, ct);
                return await ExtractFramesAtFpsAsync(mediaPath, fps: 12, ct);
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex)
            {
                _log.LogWarning(ex, "GetKeyframesAsync failed; returning empty.");
                return new List<(byte[] Jpeg, long TsMs)>();
            }
            finally
            {
                SafeDelete(mediaPath);
                SafeDeleteDir(temp);
            }
        }
        public async Task<List<(string text, long t0, long t1)>?> GetTranscriptAsync(string url, CancellationToken ct)
        {
            var temp = MakeTempDir("yt_subs");
            string id = Guid.NewGuid().ToString("N");
            try
            {
                // Ask yt-dlp to download auto-sub (en) only
                var psi = BaseYtDlp(url);
                psi.ArgumentList.Add("--skip-download");
                psi.ArgumentList.Add("--write-auto-sub");
                psi.ArgumentList.Add("--sub-lang"); psi.ArgumentList.Add("en");
                psi.ArgumentList.Add("--convert-subs"); psi.ArgumentList.Add("vtt");
                psi.ArgumentList.Add("-o"); psi.ArgumentList.Add(Path.Combine(temp, id));
                _log.LogInformation("yt-dlp subs: {exe} {args}", _ytDlpPath, string.Join(' ', psi.ArgumentList));
                await RunAndThrowOnNonZeroAsync(psi, ct);

                // Find any .vtt generated (en-first)
                var vtt = Directory.EnumerateFiles(temp, $"{id}*.vtt").OrderBy(p => p.Contains(".en.vtt") ? 0 : 1).FirstOrDefault();
                if (vtt == null)
                {
                    _log.LogWarning("No VTT transcript found for {url}", url);
                    return new List<(string text, long t0, long t1)>();
                }
                return ParseVtt(File.ReadAllText(vtt));
            }
            catch (OperationCanceledException) { throw; }
            catch (Exception ex)
            {
                _log.LogWarning(ex, "GetTranscriptAsync failed; returning empty.");
                return new List<(string text, long t0, long t1)>();
            }
            finally
            {
                SafeDeleteDir(temp);
            }
        }
        private async Task DownloadBestAsync(string url, string outPath, bool audioOnly, CancellationToken ct)
        {
            // rotate client + formats to mitigate SABR/403 and missing formats
            string[] clients = new[] { "android", "web", "ios", "tv" };
            string[] fmts = audioOnly
                ? new[] { "bestaudio[ext=m4a]/140/bestaudio/best" }
                : new[] { "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bv*+ba/bestvideo+bestaudio/best" };

            var lastErr = new StringBuilder();
            foreach (var client in clients)
            {
                foreach (var fmt in fmts)
                {
                    ct.ThrowIfCancellationRequested();

                    var psi = BaseYtDlp(url);

                    // ✅ Only for video cases (lets audio-only remain m4a cleanly)
                    if (!audioOnly)
                    {
                        psi.ArgumentList.Add("--merge-output-format");
                        psi.ArgumentList.Add("mp4");
                    }

                    psi.ArgumentList.Add("--no-part");
                    psi.ArgumentList.Add("--no-playlist");
                    psi.ArgumentList.Add("--no-color");
                    psi.ArgumentList.Add("--newline");
                    psi.ArgumentList.Add("--force-ipv4");
                    psi.ArgumentList.Add("--geo-bypass");
                    psi.ArgumentList.Add("--sleep-requests"); psi.ArgumentList.Add("1");
                    psi.ArgumentList.Add("--sleep-interval"); psi.ArgumentList.Add("1");
                    psi.ArgumentList.Add("--max-sleep-interval"); psi.ArgumentList.Add("3");
                    psi.ArgumentList.Add("--retries"); psi.ArgumentList.Add("10");
                    psi.ArgumentList.Add("--fragment-retries"); psi.ArgumentList.Add("10");
                    psi.ArgumentList.Add("--user-agent"); psi.ArgumentList.Add(UA);
                    psi.ArgumentList.Add("--extractor-args"); psi.ArgumentList.Add($"youtube:player_client={client}");

                    if (!string.IsNullOrWhiteSpace(_cookiesTxtPath))
                    {
                        psi.ArgumentList.Add("--cookies");
                        psi.ArgumentList.Add(_cookiesTxtPath!);
                    }
                    else if (!string.IsNullOrWhiteSpace(_cookiesFromBrowser))
                    {
                        psi.ArgumentList.Add($"--cookies-from-browser={_cookiesFromBrowser}");
                    }

                    psi.ArgumentList.Add("-f"); psi.ArgumentList.Add(fmt);
                    psi.ArgumentList.Add("-o"); psi.ArgumentList.Add(outPath);

                    // ✅ Important on Windows: run in the tool's folder
                    psi.WorkingDirectory = Path.GetDirectoryName(_ytDlpPath)!;

                    _log.LogInformation("yt-dlp: {exe} -f {fmt} (client={client}) -o {out}", _ytDlpPath, fmt, client, outPath);
                    var (code, _, stderr) = await RunAsync(psi, ct);
                    if (code == 0 && File.Exists(outPath)) return;

                    lastErr.AppendLine($"[{client}/{fmt}] exit={code} err={stderr}");
                    bool sabr = stderr.IndexOf("SABR", StringComparison.OrdinalIgnoreCase) >= 0;
                    bool e403 = stderr.IndexOf("403", StringComparison.OrdinalIgnoreCase) >= 0
                             || stderr.IndexOf("Forbidden", StringComparison.OrdinalIgnoreCase) >= 0;
                    await Task.Delay(sabr || e403 ? 800 : 400, ct);
                }
            }
            throw new InvalidOperationException("yt-dlp download failed after client/format rotation.\n" + lastErr);
        }
        private async Task<List<(byte[] Jpeg, long TsMs)>> ExtractFramesAtFpsAsync(string mediaPath, double fps, CancellationToken ct)
        {
            var outDir = Path.Combine(Path.GetTempPath(), "yt_frames", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(outDir);

            var psi = new ProcessStartInfo
            {
                FileName = _ffmpegPath,
                UseShellExecute = false,
                RedirectStandardOutput = false,   // keep false; we won’t read stdout
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add("-hide_banner");
            psi.ArgumentList.Add("-loglevel"); psi.ArgumentList.Add("error");
            psi.ArgumentList.Add("-i"); psi.ArgumentList.Add(mediaPath);
            psi.ArgumentList.Add("-vf"); psi.ArgumentList.Add($"fps={fps.ToString(System.Globalization.CultureInfo.InvariantCulture)}");
            psi.ArgumentList.Add(Path.Combine(outDir, "%06d.jpg"));
            psi.WorkingDirectory = Path.GetDirectoryName(_ffmpegPath)!;

            // ⬇️ REPLACE your old RunAsync(...) line with these two lines:
            var code = await RunNoStdoutAsync(psi, ct);
            if (code != 0) _log.LogWarning("ffmpeg fps extract failed (exit={Code})", code);

            var files = Directory.GetFiles(outDir, "*.jpg").OrderBy(p => p).ToList();
            var outList = new List<(byte[] Jpeg, long TsMs)>(files.Count);
            var stepMs = (long)Math.Round(1000.0 / fps);

            for (int i = 0; i < files.Count; i++)
            {
                ct.ThrowIfCancellationRequested();
                var jpg = await File.ReadAllBytesAsync(files[i], ct);
                outList.Add((jpg, i * stepMs));
            }
            try { Directory.Delete(outDir, true); } catch { }
            return outList;
        }
        private ProcessStartInfo BaseYtDlp(string url)
        {
            var psi = new ProcessStartInfo
            {
                FileName = _ytDlpPath,
                UseShellExecute = false,
                RedirectStandardError = true,
                RedirectStandardOutput = true,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add(url);
            return psi;
        }
        private async Task<List<long>> ProbeKeyframePtsAsync(string mediaPath, CancellationToken ct)
        {
            // Prefer a query that asks ffprobe to skip non-key frames and output CSV pts_time only
            var psi = new ProcessStartInfo
            {
                FileName = _ffprobePath,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            // Only keyframes, only pts_time, as CSV
            psi.ArgumentList.Add("-v"); psi.ArgumentList.Add("error");
            psi.ArgumentList.Add("-select_streams"); psi.ArgumentList.Add("v:0");
            psi.ArgumentList.Add("-skip_frame"); psi.ArgumentList.Add("nokey");
            psi.ArgumentList.Add("-show_frames");
            psi.ArgumentList.Add("-show_entries"); psi.ArgumentList.Add("frame=pkt_pts_time");
            psi.ArgumentList.Add("-of"); psi.ArgumentList.Add("csv=p=0");
            psi.ArgumentList.Add(mediaPath);
            psi.WorkingDirectory = Path.GetDirectoryName(_ffprobePath)!; // important on Windows

            var (code, stdout, stderr) = await RunAsync(psi, ct);
            if (code != 0) throw new InvalidOperationException($"ffprobe failed: {stderr}");

            var pts = new List<long>(2048);
            foreach (var line in stdout.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                if (double.TryParse(line.Trim(), System.Globalization.NumberStyles.Float,
                                    System.Globalization.CultureInfo.InvariantCulture, out var sec))
                    pts.Add((long)Math.Round(sec * 1000.0));
            }

            return pts;
        }
        private async Task<byte[]?> ExtractJpegAsync(string mediaPath, long tsMs, CancellationToken ct)
        {
            // ffmpeg -ss <sec> -i input -frames:v 1 -f mjpeg pipe:1
            string ss = (tsMs / 1000.0).ToString("0.000", CultureInfo.InvariantCulture);
            var psi = new ProcessStartInfo
            {
                FileName = _ffmpegPath,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true
            };
            psi.ArgumentList.Add("-nostdin");
            psi.ArgumentList.Add("-hide_banner");
            psi.ArgumentList.Add("-loglevel"); psi.ArgumentList.Add("error");
            psi.ArgumentList.Add("-ss"); psi.ArgumentList.Add(ss);
            psi.ArgumentList.Add("-i"); psi.ArgumentList.Add(mediaPath);
            psi.ArgumentList.Add("-frames:v"); psi.ArgumentList.Add("1");
            psi.ArgumentList.Add("-f"); psi.ArgumentList.Add("mjpeg");
            psi.ArgumentList.Add("pipe:1");

            var (code, stdout, stderr) = await RunBytesAsync(psi, ct);
            if (code != 0 || stdout == null || stdout.Length == 0)
            {
                _log.LogWarning("ffmpeg -ss {ss} JPEG extract failed: {err}", ss, stderr);
                return null;
            }
            return stdout;
        }
        private static string MakeTempDir(string prefix)
        {
            string root = Path.Combine(Path.GetTempPath(), prefix);
            Directory.CreateDirectory(root);
            string dir = Path.Combine(root, Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(dir);
            return dir;
        }
        private static void SafeDelete(string? path)
        {
            try { if (!string.IsNullOrEmpty(path) && File.Exists(path)) File.Delete(path); } catch { }
        }
        private static void SafeDeleteDir(string? dir)
        {
            try { if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
        }
        private static async Task<(int code, string stdout, string stderr)> RunAsync(ProcessStartInfo psi, CancellationToken ct)
        {
            using var p = Process.Start(psi)!;
            var stdoutTask = p.StandardOutput.ReadToEndAsync();
            var stderrTask = p.StandardError.ReadToEndAsync();
            await Task.WhenAll(stdoutTask, stderrTask, p.WaitForExitAsync(ct));
            return (p.ExitCode, stdoutTask.Result, stderrTask.Result);
        }
        private static async Task<int> RunNoStdoutAsync(ProcessStartInfo psi, CancellationToken ct)
        {
            using var p = Process.Start(psi)!;
            var stderrTask = p.StandardError.ReadToEndAsync();
            await Task.WhenAll(stderrTask, p.WaitForExitAsync(ct));
            return p.ExitCode;
        }
        private static async Task<(int code, byte[]? stdout, string stderr)> RunBytesAsync(ProcessStartInfo psi, CancellationToken ct)
        {
            using var p = Process.Start(psi)!;
            using var ms = new MemoryStream();
            var copyTask = p.StandardOutput.BaseStream.CopyToAsync(ms, ct);
            var stderrTask = p.StandardError.ReadToEndAsync();
            await Task.WhenAll(copyTask, stderrTask, p.WaitForExitAsync(ct));
            return (p.ExitCode, ms.ToArray(), stderrTask.Result);
        }
        private static async Task RunAndThrowOnNonZeroAsync(ProcessStartInfo psi, CancellationToken ct)
        {
            var (code, stdout, stderr) = await RunAsync(psi, ct);
            if (code != 0)
                throw new InvalidOperationException($"Process failed (exit={code})\nSTDERR:\n{stderr}\nSTDOUT:\n{stdout}");
        }
    }
    internal static class VttParsing
    {
        private static readonly Regex RxCue =
            new(@"(?<t0>\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(?<t1>\d{2}:\d{2}:\d{2}\.\d{3}).*",
                RegexOptions.Compiled);

        public static List<(string text, long t0, long t1)> ParseVtt(string vtt)
        {
            var lines = vtt.Replace("\r\n", "\n").Split('\n');
            var result = new List<(string, long, long)>(1024);

            int i = 0;
            while (i < lines.Length)
            {
                var line = lines[i].Trim();
                i++;

                if (line.Length == 0 || line.StartsWith("WEBVTT", StringComparison.OrdinalIgnoreCase))
                    continue;

                var m = RxCue.Match(line);
                if (!m.Success) continue;

                var t0 = ToMs(m.Groups["t0"].Value);
                var t1 = ToMs(m.Groups["t1"].Value);

                var sb = new StringBuilder();
                while (i < lines.Length && !string.IsNullOrWhiteSpace(lines[i]))
                {
                    if (!lines[i].StartsWith("NOTE", StringComparison.OrdinalIgnoreCase))
                        sb.AppendLine(lines[i].Trim());
                    i++;
                }
                var text = sb.ToString().Trim();
                if (!string.IsNullOrEmpty(text))
                    result.Add((text, t0, t1));
            }
            return result;
        }

        private static long ToMs(string hhmmss)
        {
            // 00:01:23.456
            if (TimeSpan.TryParseExact(hhmmss, @"hh\:mm\:ss\.fff", CultureInfo.InvariantCulture, out var ts))
                return (long)ts.TotalMilliseconds;
            return 0;
        }
    }
}
