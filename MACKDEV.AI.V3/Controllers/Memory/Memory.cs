using System.Drawing;
using System.Threading.Channels;
using MACKDEV.AI.Memory;
using MACKDEV.AI.Persistence;
using MessagePack;
using Microsoft.Data.SqlClient;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
namespace MACKDEV.AI.Persistence
{
    public enum MemTier { ShortTerm, LongTerm, Cold }

    public interface IEdgeStore
    {
        Task UpsertNodeAsync(string id, string kind, long tsMs, int usesDelta = 1, CancellationToken ct = default);
        Task UpsertEdgesAsync(IEnumerable<(string from, string to, string type, float w, long tsMs, int countDelta)> batch, CancellationToken ct = default);
    }
    public interface IBatchingMemoryStore
    {
        ValueTask EnqueueAsync(AIMemory mem, CancellationToken ct = default);
        Task FlushAsync(CancellationToken ct = default);
    }
   // MACKDEV.AI.Persistence/EfEdgeStore.cs

        public sealed class EfEdgeStore : IEdgeStore
        {
            private readonly IDbContextFactory<MACKAINeuronContext> _dbf;
            private static float Decay(float w, long lastMs, long nowMs, double tauMinutes = 30.0)
            {
                if (w <= 0) return 0;
                var dt = Math.Max(0, nowMs - lastMs);
                var tau = Math.Max(1.0, tauMinutes) * 60_000.0;
                var g = Math.Exp(-dt / tau);
                return (float)(w * g);
            }

            public EfEdgeStore(IDbContextFactory<MACKAINeuronContext> dbf) => _dbf = dbf;

            public async Task UpsertNodeAsync(string id, string kind, long tsMs, int usesDelta = 1, CancellationToken ct = default)
            {
                await using var db = await _dbf.CreateDbContextAsync(ct);
                var n = await db.AIGraphNodes.FindAsync(new object[] { id }, ct);
                if (n is null)
                {
                    n = new AIGraphNode { Id = id, Kind = kind, FirstMs = tsMs, LastMs = tsMs, Uses = Math.Max(0, usesDelta) };
                    db.AIGraphNodes.Add(n);
                }
                else
                {
                    n.LastMs = Math.Max(n.LastMs, tsMs);
                    n.FirstMs = Math.Min(n.FirstMs, tsMs);
                    if (usesDelta != 0) n.Uses = Math.Max(0, n.Uses + usesDelta);
                }
               try
            {
                await db.SaveChangesAsync(ct);
            }
            catch (DbUpdateException)
            {
                // Another writer may have inserted concurrently; retry as update
                var existing = await db.AIGraphNodes.FindAsync(new object[] { id }, ct);
                if (existing != null)
                {
                    existing.LastMs = Math.Max(existing.LastMs, tsMs);
                    existing.FirstMs = Math.Min(existing.FirstMs, tsMs);
                    if (usesDelta != 0) existing.Uses = Math.Max(0, existing.Uses + usesDelta);
                    await db.SaveChangesAsync(ct);
                }
                else throw;
            }
            }

            public async Task UpsertEdgesAsync(IEnumerable<(string from, string to, string type, float w, long tsMs, int countDelta)> batch, CancellationToken ct = default)
            {
                var items = batch.ToList();
                if (items.Count == 0) return;
                await using var db = await _dbf.CreateDbContextAsync(ct);

          // Build exact composite keys and only fetch those rows
            static string K(string a, string b, string t) => $"{a}|{b}|{t}";
            var keyStrs = items.Select(i => K(i.from, i.to, i.type)).Distinct().ToList();

            var existing = new List<AIGraphEdge>(keyStrs.Count);
            const int CHUNK = 500;
            for (int i = 0; i < keyStrs.Count; i += CHUNK)
            {
                var slice = keyStrs.Skip(i).Take(CHUNK).ToList();
                var part = await db.AIGraphEdges
                    .Where(e => slice.Contains(e.FromId + "|" + e.ToId + "|" + e.Type))
                    .ToListAsync(ct);
                existing.AddRange(part);
            }
            var map = existing.ToDictionary(e => (e.FromId, e.ToId, e.Type));

            foreach (var i in items)
                {
                    if (!map.TryGetValue((i.from, i.to, i.type), out var e))
                    {
                        e = new AIGraphEdge
                        {
                            FromId = i.from,
                            ToId = i.to,
                            Type = i.type,
                            Weight = Math.Clamp(i.w, 0f, 1f),
                            Count = Math.Max(0, i.countDelta),
                            FirstMs = i.tsMs,
                            LastMs = i.tsMs
                        };
                        db.AIGraphEdges.Add(e);
                        map[(i.from, i.to, i.type)] = e;
                    }
                    else
                    {
                    // decay old weight to "now", then add new weight
                    e.Weight = Math.Clamp(Decay(e.Weight, e.LastMs, i.tsMs) + i.w, 0f, 1f);
                    e.Count = Math.Max(0, e.Count + Math.Max(0, i.countDelta));
                        e.LastMs = Math.Max(e.LastMs, i.tsMs);
                    }
                }

                try
                {
                    await db.SaveChangesAsync(ct);
                }
                catch (DbUpdateException)
                {
                    // Likely PK race from another writer. Re-load current rows and retry once.
                    db.ChangeTracker.Clear();

                    var existing2 = new List<AIGraphEdge>(keyStrs.Count);
                    for (int i = 0; i < keyStrs.Count; i += CHUNK)
                    {
                        var slice = keyStrs.Skip(i).Take(CHUNK).ToList();
                        var part = await db.AIGraphEdges
                            .Where(e => slice.Contains(e.FromId + "|" + e.ToId + "|" + e.Type))
                            .ToListAsync(ct);
                        existing2.AddRange(part);
                    }
                    var map2 = existing2.ToDictionary(e => (e.FromId, e.ToId, e.Type));

                    foreach (var i in items)
                    {
                        if (!map2.TryGetValue((i.from, i.to, i.type), out var e))
                        {
                            e = new AIGraphEdge
                            {
                                FromId = i.from,
                                ToId = i.to,
                                Type = i.type,
                                Weight = Math.Clamp(i.w, 0f, 1f),
                                Count = Math.Max(0, i.countDelta),
                                FirstMs = i.tsMs,
                                LastMs = i.tsMs
                            };
                            db.AIGraphEdges.Add(e);
                            map2[(i.from, i.to, i.type)] = e;
                        }
                        else
                        {
                            e.Weight = Math.Clamp(Decay(e.Weight, e.LastMs, i.tsMs) + i.w, 0f, 1f);
                            e.Count = Math.Max(0, e.Count + Math.Max(0, i.countDelta));
                            e.LastMs = Math.Max(e.LastMs, i.tsMs);
                        }
                    }
                    await db.SaveChangesAsync(ct);
                }
            }
        }

    public sealed class BatchingEdgeOptions
    {
        public int ChannelCapacity { get; set; } = 8192;
        public int BatchSize { get; set; } = 512;
        public int MaxDrainPerLoop { get; set; } = 4000;
        public TimeSpan FlushInterval { get; set; } = TimeSpan.FromMilliseconds(200);
    }

    public interface IBatchingEdgeStore
    {
        ValueTask UpsertNodeAsync(string id, string kind, long ts, int usesDelta = 1, CancellationToken ct = default);
        ValueTask UpsertEdgeAsync(string from, string to, string type, float w, long ts, int countDelta = 1, CancellationToken ct = default);
        Task FlushAsync(CancellationToken ct = default);
    }

    // /* mirror BatchingMemoryStore */
    public sealed class BatchingEdgeStore : IBatchingEdgeStore, IHostedService, IDisposable
    {
        private readonly IEdgeStore _inner;
        private readonly ILogger<BatchingEdgeStore> _log;
        private readonly BatchingEdgeOptions _opt;

        private readonly Channel<NodeMsg> _nodes;
        private readonly Channel<EdgeMsg> _edges;

        private readonly CancellationTokenSource _cts = new();
        private Task? _pump;

        private record NodeMsg(string Id, string Kind, long Ts, int UsesDelta);
        private record EdgeMsg(string From, string To, string Type, float W, long Ts, int CountDelta);

        public BatchingEdgeStore(IEdgeStore inner, ILogger<BatchingEdgeStore> log, IOptions<BatchingEdgeOptions>? opt = null)
        {
            _inner = inner;
            _log = log;
            _opt = opt?.Value ?? new BatchingEdgeOptions();

            var nodeOpts = new BoundedChannelOptions(_opt.ChannelCapacity)
            { SingleReader = true, SingleWriter = false, FullMode = BoundedChannelFullMode.DropOldest };
            var edgeOpts = new BoundedChannelOptions(_opt.ChannelCapacity)
            { SingleReader = true, SingleWriter = false, FullMode = BoundedChannelFullMode.DropOldest };

            _nodes = Channel.CreateBounded<NodeMsg>(nodeOpts);
            _edges = Channel.CreateBounded<EdgeMsg>(edgeOpts);
        }

        public ValueTask UpsertNodeAsync(string id, string kind, long ts, int usesDelta = 1, CancellationToken ct = default)
        {
            if (!_nodes.Writer.TryWrite(new NodeMsg(id, kind, ts, usesDelta)))
                return _nodes.Writer.WriteAsync(new NodeMsg(id, kind, ts, usesDelta), ct);
            return ValueTask.CompletedTask;
        }

        public ValueTask UpsertEdgeAsync(string from, string to, string type, float w, long ts, int countDelta = 1, CancellationToken ct = default)
        {
            if (!_edges.Writer.TryWrite(new EdgeMsg(from, to, type, w, ts, countDelta)))
                return _edges.Writer.WriteAsync(new EdgeMsg(from, to, type, w, ts, countDelta), ct);
            return ValueTask.CompletedTask;
        }

        public async Task FlushAsync(CancellationToken ct = default)
        {
            // Coalesce nodes: keep latest ts, accumulate uses
            var nodes = new Dictionary<string, (string kind, long ts, int uses)>(StringComparer.Ordinal);
            // Coalesce edges: accumulate weights, keep latest ts, sum counts
            var edges = new Dictionary<(string from, string to, string type), (float w, long ts, int count)>();

            int drained = 0;

            // ---- Drain NODES ----
            while (_nodes.Reader.TryRead(out var n) && drained < _opt.MaxDrainPerLoop)
            {
                drained++;
                if (!nodes.TryGetValue(n.Id, out var s))
                {
                    nodes[n.Id] = (n.Kind, n.Ts, n.UsesDelta);
                }
                else
                {
                    var ts = Math.Max(s.ts, n.Ts);
                    var uses = s.uses + n.UsesDelta;
                    // keep original kind (or do "last-wins": n.Kind)
                    nodes[n.Id] = (s.kind, ts, uses);
                }
            }

            // ---- Drain EDGES ----
            while (_edges.Reader.TryRead(out var e) && drained < _opt.MaxDrainPerLoop)
            {
                drained++;
                var key = (e.From, e.To, e.Type);
                if (!edges.TryGetValue(key, out var s))
                    edges[key] = (MathF.Max(0, e.W), e.Ts, Math.Max(0, e.CountDelta));
                else
                    edges[key] = (s.w + MathF.Max(0, e.W), Math.Max(s.ts, e.Ts), s.count + Math.Max(0, e.CountDelta));
            }

            // ---- Persist ----
            if (nodes.Count > 0)
                foreach (var (id, v) in nodes)
                    await _inner.UpsertNodeAsync(id, v.kind, v.ts, v.uses, ct);

            if (edges.Count > 0)
            {
                var batch = edges.Select(kv => (kv.Key.from, kv.Key.to, kv.Key.type, kv.Value.w, kv.Value.ts, kv.Value.count));
                await _inner.UpsertEdgesAsync(batch, ct);
            }
        }


        private async Task RunAsync(CancellationToken ct)
        {
            try
            {
                while (!ct.IsCancellationRequested)
                {
                    await Task.WhenAny(
                        _nodes.Reader.WaitToReadAsync(ct).AsTask(),
                        _edges.Reader.WaitToReadAsync(ct).AsTask(),
                        Task.Delay(_opt.FlushInterval, ct)
                    );
                    await FlushAsync(ct);
                }
            }
            catch (OperationCanceledException) { }
            finally { try { await FlushAsync(CancellationToken.None); } catch { } }
        }

        public Task StartAsync(CancellationToken ct)
        {
            _pump = RunAsync(_cts.Token);
            _log.LogInformation("BatchingEdgeStore started");
            return Task.CompletedTask;
        }

        public async Task StopAsync(CancellationToken ct)
        {
            try { _cts.Cancel(); if (_pump != null) await _pump.ConfigureAwait(false); }
            catch { }
            finally { await FlushAsync(CancellationToken.None); _log.LogInformation("BatchingEdgeStore stopped"); }
        }

        public void Dispose() => _cts.Cancel();
    }
    public sealed class BatchingMemoryOptions
    {
        public int BatchSize { get; set; } = 200;            // items per flush
        public int MaxDrainPerLoop { get; set; } = 2000;     // safety throttle
        public TimeSpan FlushInterval { get; set; } = TimeSpan.FromMilliseconds(200);
        public int ChannelCapacity { get; set; } = 8192;
    }
  
    public sealed class BatchingMemoryStore :
        IBatchingMemoryStore, IHostedService, IDisposable
    {
        private readonly IMemoryStore _inner;
        private readonly ILogger<BatchingMemoryStore> _log;
        private readonly BatchingMemoryOptions _opt;
        private readonly Channel<AIMemory> _ch;
        private readonly CancellationTokenSource _cts = new();
        private Task? _pump;
        private readonly string _id = Guid.NewGuid().ToString("n").Substring(0, 6);
        private long _enqCount;

        public BatchingMemoryStore(
            IMemoryStore inner,
            ILogger<BatchingMemoryStore> log,
            IOptions<BatchingMemoryOptions>? opt = null)
        {
            _inner = inner;
            _log = log;
            _opt = opt?.Value ?? new BatchingMemoryOptions();
            var chanOpts = new BoundedChannelOptions(_opt.ChannelCapacity)
            {
                SingleReader = true,
                SingleWriter = false,
                FullMode = BoundedChannelFullMode.DropOldest
            };
            _ch = Channel.CreateBounded<AIMemory>(chanOpts);
        }

        public ValueTask EnqueueAsync(AIMemory mem, CancellationToken ct = default)
        {
            _log.LogDebug("batch: enqueue {Mod} id={Id} score={Score:F2}", mem.Modality, mem.Id, mem.RetentionScore);

            Interlocked.Increment(ref _enqCount);
            //_log.LogInformation("MEM ENQ id={id} total={n}", _id, _enqCount);
            // Non-blocking try; if full, drop oldest by config above
            if (!_ch.Writer.TryWrite(mem))
            {
                // Best-effort fallback: wait briefly
                return _ch.Writer.WriteAsync(mem, ct);
            }
            return ValueTask.CompletedTask;
        }

        public async Task FlushAsync(CancellationToken ct = default)
        {
            // Drain everything currently available
            var batch = new List<AIMemory>(_opt.BatchSize);
            while (_ch.Reader.TryRead(out var item))
            {
                batch.Add(item);
                if (batch.Count >= _opt.MaxDrainPerLoop) break;
            }
            if (batch.Count > 0)
            {
                try
                {
                    await _inner.SaveManyAsync(batch, ct);
                    //_log.LogInformation("batch: flushed {Count} rows (timed)", batch.Count);
                }
                catch (Exception ex)
                {
                    _log.LogWarning(ex, "BatchingMemoryStore flush failed; retrying individually");
                    // Try individual saves to limit data loss
                    foreach (var m in batch)
                    {
                        try { await _inner.SaveAsync(m, ct); }
                        catch (Exception ex2) { _log.LogError(ex2, "Save failed for memory {Id}", m.Id); }
                    }
                }
            }
        }

        // Background pump
        private async Task RunAsync(CancellationToken ct)
        {
            var interval = _opt.FlushInterval;
            var nextTick = Task.Delay(interval, ct);

            try
            {
                while (!ct.IsCancellationRequested)
                {
                    var batch = new List<AIMemory>(_opt.BatchSize);

                    // Wait for at least one item or a tick
                    var readTask = _ch.Reader.ReadAsync(ct).AsTask();
                    var done = await Task.WhenAny(readTask, nextTick).ConfigureAwait(false);

                    if (done == nextTick)
                    {
                        // Timed flush — drain whatever is available
                        await FlushAsync(ct);
                        nextTick = Task.Delay(interval, ct);
                        continue;
                    }

                    // We got one item (no exception thrown)
                    var first = await readTask;
                    batch.Add(first);

                    // Try to fill up to BatchSize (non-blocking)
                    while (batch.Count < _opt.BatchSize && _ch.Reader.TryRead(out var item))
                        batch.Add(item);

                    try
                    {
                        await _inner.SaveManyAsync(batch, ct);
                       // _log.LogInformation("batch: flushed {Count} rows (batch)", batch.Count);
                    }
                    catch (Exception ex)
                    {
                        _log.LogWarning(ex, "BatchingMemoryStore flush failed; retrying individually");
                        foreach (var m in batch)
                        {
                            try { await _inner.SaveAsync(m, ct); }
                            catch (Exception ex2) { _log.LogError(ex2, "Save failed for memory {Id}", m.Id); }
                        }
                    }
                }
            }
            catch (OperationCanceledException) { /* normal on shutdown */ }
            catch (Exception ex)
            {
                _log.LogError(ex, "BatchingMemoryStore pump crashed");
            }
            finally
            {
                // final drain on stop
                try { await FlushAsync(CancellationToken.None); } catch { /* ignore */ }
            }
        }

        public Task StartAsync(CancellationToken cancellationToken)
        {
            _pump = RunAsync(_cts.Token);
            _log.LogInformation("BatchingMemoryStore started id={id}", _id);
            return Task.CompletedTask;
        }

        public async Task StopAsync(CancellationToken cancellationToken)
        {
            try
            {
                _cts.Cancel();
                if (_pump != null) await _pump.ConfigureAwait(false);
            }
            catch { /* ignore */ }
            finally
            {
                await FlushAsync(CancellationToken.None);
                _log.LogInformation("BatchingMemoryStore stopped");
            }
        }

        public void Dispose()
        {
            _cts.Cancel();
            _cts.Dispose();
        }
    }
    public interface IMemoryStore
    {
        Task AdjustRetentionAsync(string id, float delta, int usesDelta, long lastAccessMs, CancellationToken ct);

        IDictionary<string, int> GetDegreeHint(string[] ids, long nowMs);
        //Task<List<AIMemory>> GetNearestByEmbeddingAsync(this IMemoryStore store,float[] queryEmb,Modality modality,int topK = 16,long? sinceMs = null,float minCosine = 0.55f,CancellationToken ct = default);
        Task BumpUsageAsync(IEnumerable<string> ids, long tsMs, float retentionBoost = 0f, bool pinIfPopular = true);
        Task SaveAsync(AIMemory mem, CancellationToken ct = default);
        Task SaveManyAsync(IEnumerable<AIMemory> memories, CancellationToken ct = default);

        Task<AIMemory?> GetAsync(string id, CancellationToken ct = default);
        Task<List<AIMemory>> GetByIdsAsync(IEnumerable<string> ids, CancellationToken ct = default);

        Task<List<AIMemory>> GetRangeAsync(
            Modality? modality = null,
            string? source = null,
            string? sourceRef = null,
            long? startTsMs = null,
            long? endTsMs = null,
            int take = 256,
            CancellationToken ct = default);

        Task<List<AIMemory>> RecentAsync(
            Modality modality,
            string source,
            string sourceRef,
            long sinceTsMs,
            int take = 64,
            CancellationToken ct = default);

        Task NullBlobAsync(string id, CancellationToken ct = default);
        Task<int> NullBlobOlderThanAsync(DateTime utcCutoff, CancellationToken ct = default);
    }
    public sealed class EfMemoryStore : IMemoryStore, IMemoryNearest
    {
        private readonly IDbContextFactory<MACKAINeuronContext> _dbf;
        private readonly ILogger<EfMemoryStore> _log;

        public EfMemoryStore(IDbContextFactory<MACKAINeuronContext> dbf, ILogger<EfMemoryStore> log)
        {
            _dbf = dbf;
            _log = log;
        }
        /// <summary>
        /// In-proc cosine similarity over a bounded candidate pool (safe fallback).
        /// Swap for pgvector / SQL Server vector index later; signature stays the same.
        /// </summary>
        /// 
        public async Task AdjustRetentionAsync(string id, float delta, int usesDelta, long lastAccessMs, CancellationToken ct)
        {
            // Clamp delta small to avoid jumps (safety)
            var d = Math.Clamp(delta, -0.20f, 0.30f);

            await using var db = await _dbf.CreateDbContextAsync(ct);
            var m = await db.AIMemory.FirstOrDefaultAsync(x => x.Id == id, ct);
            if (m == null) return;

            // RetentionScore is 0..1
            var current = m.RetentionScore;
            var next = current + d;
            if (float.IsNaN(next) || float.IsInfinity(next)) next = current; // guard
            m.RetentionScore = Math.Clamp(next, 0f, 1f);

            // Uses is non-nullable int in your model
            m.Uses = Math.Max(0, m.Uses + usesDelta);

            // LastAccessedMs: trust caller
            m.LastAccessedMs = lastAccessMs;

            // Save
            await db.SaveChangesAsync(ct);
        }


        public IDictionary<string, int> GetDegreeHint(string[] ids, long nowMs)
        {
            using var db = _dbf.CreateDbContext();
            // Very small aggregate: degree in last ~3 days
            long cutoff = nowMs - 3L * 24 * 3600 * 1000;
            var res = db.AIGraphEdges
                .Where(e => ids.Contains(e.FromId) && e.LastMs >= cutoff)
                .GroupBy(e => e.FromId)
                .Select(g => new { Id = g.Key, Deg = g.Sum(x => x.Count) })
                .ToDictionary(x => x.Id, x => x.Deg);
            return res;
        }
        public async Task<List<AIMemory>> GetNearestByEmbeddingAsync(
            float[] queryEmb,
            Modality modality,
            int topK = 16,
            long? sinceMs = null,
            float minCosine = 0.55f,
            CancellationToken ct = default)
        {
            if (queryEmb == null || queryEmb.Length == 0) return new();

            await using var db = await _dbf.CreateDbContextAsync(ct);
            var q = db.AIMemory.AsNoTracking()
                .Where(m => m.Modality == modality && m.Embed != null);

            if (sinceMs is long s) q = q.Where(m => m.TsEndMs >= s);

            // Prefilter: recent + retained; keep CPU small.
            var pre = await q
               .OrderByDescending(m => (m.LastAccessedMs > 0 ? m.LastAccessedMs : m.TsEndMs))
                .ThenByDescending(m => m.RetentionScore)
                .Take(Math.Max(256, topK * 16))
                .Select(m => new {
                    m.Id, m.Modality, m.TsStartMs, m.TsEndMs,
                    m.Source, m.SourceRef, m.RetentionScore, m.Embed
                })
                .ToListAsync(ct);

            static float Cos(float[] a, float[] b)
            {
                int n = Math.Min(a.Length, b.Length);
                double dot = 0, na = 0, nb = 0;
                for (int i = 0; i < n; i++) { var va = a[i]; var vb = b[i]; dot += va * vb; na += va * va; nb += vb * vb; }
                if (na <= 1e-8 || nb <= 1e-8) return 0f;
                return (float)(dot / (Math.Sqrt(na) * Math.Sqrt(nb)));
            }

            var ranked = pre
                .Where(c => c.Embed != null && c.Embed.Length == queryEmb.Length)
                .Select(c => (mem: c, sim: Cos(queryEmb, c.Embed!)))
                .Where(x => x.sim >= minCosine)
                .OrderByDescending(x => x.sim)
                .Take(topK)
                .Select(x => new AIMemory {
                    Id = x.mem.Id,
                    Modality = x.mem.Modality,
                    TsStartMs = x.mem.TsStartMs,
                    TsEndMs = x.mem.TsEndMs,
                    Source = x.mem.Source,
                    SourceRef = x.mem.SourceRef,
                    Embed = x.mem.Embed,
                    RetentionScore = x.mem.RetentionScore
                })
                .ToList();

            return ranked;
        }


        public async Task BumpUsageAsync(IEnumerable<string> ids, long tsMs, float retentionBoost = 0f, bool pinIfPopular = true)
        {
            var idList = ids?.Where(s => !string.IsNullOrWhiteSpace(s)).Distinct().ToList() ?? new();
            if (idList.Count == 0) return;

            await using var db = await _dbf.CreateDbContextAsync();
            var rows = await db.AIMemory.Where(m => idList.Contains(m.Id)).ToListAsync();

            foreach (var r in rows)
            {
                r.Uses += 1;
                r.LastAccessedMs = tsMs;

                if (Math.Abs(retentionBoost) > 1e-6)
                    r.RetentionScore = Math.Clamp(r.RetentionScore + retentionBoost, 0f, 1f);

                if (pinIfPopular && r.Uses >= 3)
                    r.Flags |= (int)MemoryFlags.StrongExemplar;
            }
            await db.SaveChangesAsync();
        }
        public async Task SaveAsync(AIMemory mem, CancellationToken ct = default)
         {
            if (mem == null) return;
            await using var db = await _dbf.CreateDbContextAsync(ct);

            // Fast path: if an external component chose a natural Id, avoid duplicates.
            try
            {
                db.AIMemory.Add(mem);
                await db.SaveChangesAsync(ct);
            }
            catch (Microsoft.EntityFrameworkCore.DbUpdateException ex)
            {
                // SQL Server: 2627 = PK violation, 2601 = unique index violation
                var sql = ex.InnerException as Microsoft.Data.SqlClient.SqlException;
                if (sql != null && (sql.Number == 2627 || sql.Number == 2601))
                {
                    // Row already exists → ignore or do a light update (LastAccessedMs if newer)
                    db.ChangeTracker.Clear();
                    var existing = await db.AIMemory.AsNoTracking().FirstOrDefaultAsync(m => m.Id == mem.Id, ct);
                    if (existing != null && mem.LastAccessedMs > existing.LastAccessedMs)
                    {
                        existing.LastAccessedMs = mem.LastAccessedMs;
                        db.AIMemory.Update(existing);
                        await db.SaveChangesAsync(ct);
                    }
                }
                else throw;
            }
        }

        public async Task SaveManyAsync(IEnumerable<AIMemory> memories, CancellationToken ct = default)
        {
            if (memories == null) return;
            var list = memories.Where(m => m != null).ToList();
            if (list.Count == 0) return;

            await using var db = await _dbf.CreateDbContextAsync(ct);
            try
            {
                await db.AIMemory.AddRangeAsync(list, ct);
                var changes = await db.SaveChangesAsync(ct);
            }
            catch (Microsoft.EntityFrameworkCore.DbUpdateException ex)
            {
                var sql = ex.InnerException as Microsoft.Data.SqlClient.SqlException;
                if (sql != null && (sql.Number == 2627 || sql.Number == 2601))
                {
                    // Fall back to per-row save to salvage non-duplicates
                    foreach (var m in list)
                        try { db.AIMemory.Add(m); await db.SaveChangesAsync(ct); }
                        catch (Microsoft.EntityFrameworkCore.DbUpdateException ex2)
                        {
                            var sql2 = ex2.InnerException as Microsoft.Data.SqlClient.SqlException;
                            if (sql2 != null && (sql2.Number == 2627 || sql2.Number == 2601))
                            {
                                db.ChangeTracker.Clear();
                                var existing = await db.AIMemory.AsNoTracking().FirstOrDefaultAsync(x => x.Id == m.Id, ct);
                                if (existing != null && m.LastAccessedMs > existing.LastAccessedMs)
                                { existing.LastAccessedMs = m.LastAccessedMs; db.AIMemory.Update(existing); await db.SaveChangesAsync(ct); }
                            }
                            else throw;
                        }
                }
                else throw;
            }

        }

        public async Task<AIMemory?> GetAsync(string id, CancellationToken ct = default)
        {
            if (string.IsNullOrWhiteSpace(id)) return null;
            await using var db = await _dbf.CreateDbContextAsync(ct);
            return await db.AIMemory.FirstOrDefaultAsync(x => x.Id == id, ct);
        }

        public async Task<List<AIMemory>> GetByIdsAsync(IEnumerable<string> ids, CancellationToken ct = default)
        {
            var idList = ids?.Where(s => !string.IsNullOrWhiteSpace(s)).Distinct().ToList() ?? new();
            if (idList.Count == 0) return new();

            await using var db = await _dbf.CreateDbContextAsync(ct);
            return await db.AIMemory
                .Where(m => idList.Contains(m.Id))
                .ToListAsync(ct);
        }

        public async Task<List<AIMemory>> GetRangeAsync(
            Modality? modality = null,
            string? source = null,
            string? sourceRef = null,
            long? startTsMs = null,
            long? endTsMs = null,
            int take = 256,
            CancellationToken ct = default)
        {
            await using var db = await _dbf.CreateDbContextAsync(ct);
            var q = db.AIMemory.AsQueryable();

            if (modality.HasValue) q = q.Where(m => m.Modality == modality.Value);
            if (!string.IsNullOrWhiteSpace(source)) q = q.Where(m => m.Source == source);
            if (!string.IsNullOrWhiteSpace(sourceRef)) q = q.Where(m => m.SourceRef == sourceRef);
            if (startTsMs.HasValue) q = q.Where(m => m.TsEndMs >= startTsMs.Value);
            if (endTsMs.HasValue) q = q.Where(m => m.TsStartMs <= endTsMs.Value);

            q = q.OrderBy(m => m.TsStartMs).Take(Math.Max(1, take));

            return await q.ToListAsync(ct);
        }

        public async Task<List<AIMemory>> RecentAsync(
            Modality modality,
            string source,
            string sourceRef,
            long sinceTsMs,
            int take = 64,
            CancellationToken ct = default)
        {
            await using var db = await _dbf.CreateDbContextAsync(ct);
            return await db.AIMemory
                .Where(m => m.Modality == modality
                         && m.Source == source
                         && m.SourceRef == sourceRef
                         && m.TsEndMs >= sinceTsMs)
                .OrderBy(m => m.TsStartMs)
                .Take(Math.Max(1, take))
                .ToListAsync(ct);
        }

        public async Task NullBlobAsync(string id, CancellationToken ct = default)
        {
            if (string.IsNullOrWhiteSpace(id)) return;
            await using var db = await _dbf.CreateDbContextAsync(ct);
            var row = await db.AIMemory.FirstOrDefaultAsync(m => m.Id == id, ct);
            if (row == null) return;
            row.Blob = null;
            await db.SaveChangesAsync(ct);
        }

        public async Task<int> NullBlobOlderThanAsync(DateTime utcCutoff, CancellationToken ct = default)
        {
            await using var db = await _dbf.CreateDbContextAsync(ct);

            // current monotonic ms for LastAccessed gating
            var nowMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var staleAccessMs = nowMs - (6 * 60 * 60 * 1000); // >6h since access

            // Only null truly weak/unused blobs; keep stronger or recently-touched items intact.
            var rows = await db.AIMemory
                            .Where(m =>
            m.Utc <= utcCutoff &&
            m.Blob != null &&
            ((m.Flags & (int)MemoryFlags.StrongExemplar) == 0) &&
            (m.RetentionScore < 0.45f) &&
            (m.Uses < 3) &&
            (m.LastAccessedMs == 0 || m.LastAccessedMs < staleAccessMs))
                            .Select(m => new { m.Id })
                            .ToListAsync(ct);

            if (rows.Count == 0) return 0;
            const int BATCH = 500; int affected = 0;
            for (int i = 0; i < rows.Count; i += BATCH)
            {
                var chunkIds = rows.Skip(i).Take(BATCH).Select(x => x.Id).ToList();
                var chunk = await db.AIMemory.Where(m => chunkIds.Contains(m.Id)).ToListAsync(ct);
                foreach (var r in chunk) r.Blob = null;
                affected += await db.SaveChangesAsync(ct);
            }
            return affected;
        }
    }

    public sealed class AIMemory
    {
        public string Id { get; set; } = Guid.NewGuid().ToString("n");
        public DateTime Utc { get; set; } = DateTime.UtcNow;

        public Modality Modality { get; set; }
        public string Source { get; set; } = "";
        public string SourceRef { get; set; } = "";

        public long TsStartMs { get; set; }
        public long TsEndMs { get; set; }
        public int SpanIndex { get; set; }

        public string ThreadId { get; set; } = Guid.Empty.ToString("n");
        public string? ParentId { get; set; }

        public string BlobKind { get; set; } = "";  // "pcm16-16k", "audio/wav", "image/jpeg", ...
        public byte[]? Blob { get; set; }           // nullable; can be nulled on decay
        public string? Text { get; set; }           // for ASR or textual notes
        public float[]? Embed { get; set; }         // small vector (e.g., 12–128 dims)
        public string? TagsCsv { get; set; }
        public string? MetaJson { get; set; }

        // === Retention metadata (new) ===
        public float RetentionScore { get; set; } = 0f; // 0..1 salience/novelty/utility
        public long LastAccessedMs { get; set; } = 0L;  // updated when retrieved
        public int Uses { get; set; } = 0;              // times referenced in thought/retrieval
        public int Flags { get; set; } = 0;             // bitflags (see MemoryFlags)
    }
    [Flags]
    public enum MemoryFlags : int
    {
        None = 0,
        Referenced = 1 << 0,
        StrongExemplar = 1 << 1,
        Centroid = 1 << 2,

        UnitAudio = 1 << 3,   // 50–250 ms voiced units
        UnitImage = 1 << 4,   // salient crops/patches
        Synthetic = 1 << 5,   // imagination output rows

        Prediction = 1 << 6,
        Outcome = 1 << 7,
    }

    
   

    public enum PromotionLevel { None = 0, Persisted = 1, Strong = 2 }

    public enum Modality { Audio, Video, Image, Text }


    public sealed class obServerVoice
    {
        public short[] Pcm16 { get; set; } = Array.Empty<short>();
        public int SampleRate { get; set; } = 16000;
        // Optional: keep this if you find it useful on the client for logging
        public double Time { get; set; }
        public string Speaker { get; set; } = "AI";
    }

    public sealed class AIGraphNode
    {
        public string Id { get; set; } = "";        // == AIMemory.Id (1:1)
        public string Kind { get; set; } = "mem";   // "mem","centroid","afford","episode","concept"
        public long FirstMs { get; set; }
        public long LastMs { get; set; }
        public int Uses { get; set; }
    }

    public sealed class AIGraphEdge
    {
        public string FromId { get; set; } = "";
        public string ToId { get; set; } = "";
        public string Type { get; set; } = "";      // "temporal","cooccur","joint","afford","centroid","episode"
        public float Weight { get; set; }           // e.g., decayed PMI / similarity / usage bonus
        public int Count { get; set; }
        public long FirstMs { get; set; }
        public long LastMs { get; set; }
    }


    public sealed class ingest
    {
        public ingest(string source)
        {
            this.source = source;
            this.sourceRef = "noid";
            this.key = $"{this.source}:{this.sourceRef}";
        }
        public string source = "";
        public string sourceRef = "";
        public string key { get; set; } = "";
        public ingestAudio inAudio = new ingestAudio();
        public ingestVideo inVideo = new ingestVideo();
    }
    public sealed class ingestAudio
    {
        public long LastSeq = -1;
        public long LastEmitTsMs = 0;
        public readonly SortedList<long, (byte[] frame, long tsMs)> Reorder = new();
        public readonly List<(byte[] frame, long tsMs)> Pending = new();
    }
    public sealed class ingestVideo
    {
        public long LastSeq = -1;
        public readonly SortedList<long, (byte[] jpeg, int w, int h, long tsMs)> Reorder = new();
    }






    [MessagePackObject]
    public sealed class AvPacket
    {
        [Key("Seq")] public long Seq { get; set; }
        [Key("T0Ms")] public long T0Ms { get; set; }
        [Key("Audio")] public AvAudioChunk[] Audio { get; set; }
        [Key("Video")] public AvVideoFrame? Video { get; set; }
    }

    [MessagePackObject]
    public sealed class AvAudioChunk
    {
        [Key("SampleRate")] public int SampleRate { get; set; }
        [Key("Channels")] public int Channels { get; set; }
        [Key("OffsetMs")] public long OffsetMs { get; set; }
        [Key("DurationMs")] public int DurationMs { get; set; }
        [Key("Pcm16")] public byte[] Pcm16 { get; set; }
    }

    [MessagePackObject]
    public sealed class AvVideoFrame
    {
        [Key("Width")] public int Width { get; set; }
        [Key("Height")] public int Height { get; set; }
        [Key("OffsetMs")] public long OffsetMs { get; set; }
        [Key("Jpeg")] public byte[] Jpeg { get; set; }
    }


}
namespace MACKDEV.AI.Persistence
{
    public sealed class AIMemoryHash
    {
        public required string Id { get; set; }         // nvarchar(450)
        public required ulong AHash { get; set; }       // <-- ulong
        public required long LastTs { get; set; }       // bigint
    }
}



namespace MACKDEV.AI
{
    using System.Text.Json;
    using Persistence;
    public static class MemRows
    {
        public static AIMemory Prediction(
    string kind,        // e.g. "scene.voiceNext600ms" or "scene.rmsDelta800ms"
    long t0Ms,          // prediction made at
    long t1Ms,          // prediction target time (due by)
    float confidence01, // 0..1
    object spec,        // arbitrary shape you want to persist (serialized)
    string? threadId = null,
    string? parentId = null)
        {
            var json = System.Text.Json.JsonSerializer.Serialize(spec);
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "predictor",
                SourceRef = kind,
                TsStartMs = t0Ms,
                TsEndMs = t1Ms,
                SpanIndex = 0,
                ThreadId = string.IsNullOrWhiteSpace(threadId) ? Guid.Empty.ToString("n") : threadId,
                ParentId = parentId,
                BlobKind = "prediction/json",
                Blob = null,
                Text = $"prediction:{kind}",
                Embed = null,
                TagsCsv = "prediction",
                MetaJson = json,
                RetentionScore = Math.Clamp(0.35f + 0.5f * confidence01, 0f, 1f),
                LastAccessedMs = t0Ms,
                Uses = 0,
                Flags = (int)(MemoryFlags.Synthetic | MemoryFlags.Prediction)
            };
        }

        public static AIMemory Outcome(
            string predId,      // link back to the prediction row
            string kind,        // must match the prediction's SourceRef
            long tsMs,          // when scored
            float score01,      // 0..1 (1=perfect match)
            object actual,      // arbitrary evidence/actuals (serialized)
            string? notes = null)
        {
            var json = System.Text.Json.JsonSerializer.Serialize(new { score01, actual, notes });
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "predictor",
                SourceRef = $"outcome/{kind}",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                SpanIndex = 0,
                ThreadId = Guid.Empty.ToString("n"),
                ParentId = predId,
                BlobKind = "outcome/json",
                Blob = null,
                Text = $"outcome:{kind} score={score01:F2}",
                Embed = null,
                TagsCsv = "outcome;prediction",
                MetaJson = json,
                RetentionScore = Math.Clamp(0.4f + 0.5f * score01, 0f, 1f),
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)(MemoryFlags.Referenced | MemoryFlags.Synthetic | MemoryFlags.Outcome)
            };
        }
        public static AIMemory AudioUnit(AudioUnit u, float[] emb, string source = "cortex", string sourceRef = "audio-unit")
        {
            return new AIMemory
            {
                Modality = Modality.Audio,
                Source = source,
                SourceRef = sourceRef,
                TsStartMs = u.TsStartMs,
                TsEndMs = u.TsEndMs,
                SpanIndex = 0,
                BlobKind = "pcm16-16k",
                Blob = System.Buffer.ByteLength(u.Pcm16) > 0 ? ShortArrayToBytes(u.Pcm16) : null,
                Text = null,
                Embed = emb,
                TagsCsv = "unit,audio",
                MetaJson = JsonSerializer.Serialize(new { u.Prosody.PitchHz, u.Prosody.EnergyRms, u.Prosody.Zcr, u.Prosody.RateEst }),
                RetentionScore = 0.5f,
                LastAccessedMs = u.TsEndMs,
                Uses = 0,
                Flags = (int)MemoryFlags.UnitAudio
            };
        }
        public static AIMemory MentalFrame(float[] joint16, string label, long tsMs, float score = 0.55f)
        {
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "cortex",
                SourceRef = "mental-frame",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                BlobKind = "joint/16d",
                Blob = null,
                Text = label,
                Embed = joint16,
                TagsCsv = "imagine;mental",
                RetentionScore = Math.Clamp(score, 0f, 1f),
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)MemoryFlags.Synthetic
            };
        }
        public static AIMemory ImagePatch(VisionPatch p, string source = "cortex", string sourceRef = "image-patch")
        {
            return new AIMemory
            {
                Modality = Modality.Image,
                Source = source,
                SourceRef = sourceRef,
                TsStartMs = p.TsMs,
                TsEndMs = p.TsMs,
                SpanIndex = 0,
                BlobKind = "image/jpeg",
                Blob = p.Jpeg,
                Text = null,
                Embed = p.Embed,
                TagsCsv = "unit,image",
                MetaJson = JsonSerializer.Serialize(new { p.Width, p.Height }),
                RetentionScore = 0.5f,
                LastAccessedMs = p.TsMs,
                Uses = 0,
                Flags = (int)MemoryFlags.UnitImage
            };
        }

        public static AIMemory Thought(string text, long tsMs)
        {
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "cortex",
                SourceRef = "thought",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                SpanIndex = 0,
                BlobKind = "",
                Blob = null,
                Text = text,
                Embed = null,
                TagsCsv = "thought",
                MetaJson = null,
                RetentionScore = 0.3f,
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)MemoryFlags.Synthetic
            };
        }

        public static AIMemory Centroid(float[] centroid, string label, long tsMs)
        {
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "cortex",
                SourceRef = "centroid",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                SpanIndex = 0,
                BlobKind = "",
                Blob = null,
                Text = label,
                Embed = centroid,
                TagsCsv = "centroid",
                MetaJson = null,
                RetentionScore = 0.7f,
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)(MemoryFlags.Centroid | MemoryFlags.StrongExemplar)
            };
        }

        public static AIMemory Utterance(short[] pcm16, int sampleRate, long tsMs, string planSummary)
        {
            return new AIMemory
            {
                Modality = Modality.Audio,
                Source = "cortex",
                SourceRef = "utterance",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                SpanIndex = 0,
                BlobKind = "pcm16-16k",
                Blob = ShortArrayToBytes(pcm16),
                Text = null,
                Embed = null,
                TagsCsv = "utterance",
                MetaJson = JsonSerializer.Serialize(new { sampleRate, planSummary }),
                RetentionScore = 0.6f,
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)MemoryFlags.Referenced
            };
        }

        public static AIMemory GraphSnapshot(byte[] blob, long tsMs)
        {
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "graph",            // CHANGED: unify with restore
                SourceRef = "global",        // CHANGED
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                BlobKind = "graph/json",
                Blob = blob,
                Text = "graph-snap v1",
                TagsCsv = "graph;checkpoint"
            };
        }

        private static byte[] ShortArrayToBytes(short[] pcm16)
        {
            var b = new byte[pcm16.Length * 2];
            Buffer.BlockCopy(pcm16, 0, b, 0, b.Length);
            return b;
        }
        public static AIMemory Summary(string text, long tsMs, float score = 0.55f)
        {
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "cortex",
                SourceRef = "summary",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                SpanIndex = 0,
                BlobKind = "",
                Blob = null,
                Text = text,
                Embed = null,
                TagsCsv = "summary;scene",
                MetaJson = null,
                RetentionScore = Math.Clamp(score, 0f, 1f),
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)MemoryFlags.Synthetic
            };
        }

        public static bool TryAsAudioUnit(AIMemory m, out AudioUnit u, out float[]? emb)
        {
            u = default!;
            emb = null;

            if (m.Modality != Modality.Audio || m.Embed == null || m.MetaJson == null) return false;

            short[]? pcm = null;
            if (m.Blob is { Length: > 0 })
            {
                pcm = new short[m.Blob.Length / 2];
                Buffer.BlockCopy(m.Blob, 0, pcm, 0, m.Blob.Length);
            }

            try
            {
                using var doc = System.Text.Json.JsonDocument.Parse(m.MetaJson);
                float getf(string k, float d = 0f)
                {
                    if (!doc.RootElement.TryGetProperty(k, out var el)) return d;
                    if (el.TryGetDouble(out var v)) return (float)v;
                    return d;
                }

                var pros = new Prosody(getf("PitchHz"), getf("EnergyRms"), getf("Zcr"), getf("RateEst"));

                u = new AudioUnit
                {
                    TsStartMs = m.TsStartMs,
                    TsEndMs = m.TsEndMs,
                    Pcm16 = pcm ?? Array.Empty<short>(),
                    SampleRate = 16000,
                    Prosody = pros
                };
                emb = m.Embed;
                return true;
            }
            catch { return false; }
        }

                // --- Hypothesis row: "imagine first, then self-prove" ---
        // Use this when the mind infers a latent concept from small evidence.
        // Store a compact spec so future outcomes can confirm/refute and adjust retention.
        public static AIMemory Hypothesis(
            string conceptId,           // e.g., "concept:shadow-rhythm"
            float confidence01,         // initial belief 0..1
            long tsMs,
            string[]? evidenceIds = null,
            object? spec = null,        // any extra (serialized)
            string? parentId = null)
        {
            var json = System.Text.Json.JsonSerializer.Serialize(new {
                conceptId, confidence01, evidenceIds, spec
            });
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "cortex",
                SourceRef = "hypothesis",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                SpanIndex = 0,
                BlobKind = "hypothesis",
                Blob = null,
                Text = conceptId,
                Embed = null,                // optional: set to joint centroid later
                TagsCsv = "hypothesis;concept",
                MetaJson = json,
                RetentionScore = Math.Clamp(confidence01 * 0.6f + 0.2f, 0f, 1f),
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)MemoryFlags.Synthetic,
                ParentId = parentId
            };
        }

        // --- Tool use row: record effects so the mind learns which verbs work where ---
        public static AIMemory ToolUse(
            string verb, bool ok, long tsMs,
            object? payload = null,
            string? outcome = null,
            string? toolId = null)
        {
            var json = System.Text.Json.JsonSerializer.Serialize(new { ok, payload, outcome, toolId });
            return new AIMemory
            {
                Modality = Modality.Text,
                Source = "cortex",
                SourceRef = "tool-use",
                TsStartMs = tsMs,
                TsEndMs = tsMs,
                SpanIndex = 0,
                BlobKind = "tool/outcome",
                Blob = null,
                Text = $"verb:{verb}",
                Embed = null,
                TagsCsv = ok ? "tool;success" : "tool;fail",
                MetaJson = json,
                RetentionScore = ok ? 0.65f : 0.35f,     // successful uses stickier
                LastAccessedMs = tsMs,
                Uses = 0,
                Flags = (int)MemoryFlags.Referenced
            };
        }


    }
}



namespace MACKDEV.AI.Persistence
{

    public sealed class MemoryRetentionService : BackgroundService
    {
        private readonly ILogger<MemoryRetentionService> _log;
        private readonly IMemoryStore _store;
        public MemoryRetentionService(ILogger<MemoryRetentionService> log, IMemoryStore store)
        { _log = log; _store = store; }

        protected override async Task ExecuteAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    // Cheap decay: null blobs for older, low-value rows
                    var cutoffStrong = DateTime.UtcNow.AddHours(-48);
                    var cutoffWeak = DateTime.UtcNow.AddHours(-2);

                    // Keep exemplars longer; aggressively null weak/noisy blobs
                    _ = await _store.NullBlobOlderThanAsync(cutoffWeak, ct);
                    // (If you add flags for StrongExemplar, you can use a custom query to skip them)

                    // run every few minutes
                    await Task.Delay(TimeSpan.FromMinutes(5), ct);
                }
                catch (OperationCanceledException) { }
                catch (Exception ex) { _log.LogWarning(ex, "Retention sweep failed"); }
            }
        }
    }
}


namespace MACKDEV.AI.Persistence
{

    using Microsoft.Extensions.Hosting;
    using Microsoft.Extensions.Logging;
    using System;
    using System.Threading;
    using System.Threading.Tasks;
    using Persistence;


    public sealed class MemoryDecayService : IHostedService, IDisposable
    {
        private readonly IMemoryStore _mem; private readonly ILogger<MemoryDecayService> _log; private Timer? _t;
        public MemoryDecayService(IMemoryStore mem, ILogger<MemoryDecayService> log) { _mem = mem; _log = log; }
        public Task StartAsync(CancellationToken ct) { _t = new Timer(async _ => await Tick(), null, TimeSpan.FromMinutes(5), TimeSpan.FromMinutes(30)); return Task.CompletedTask; }
        public Task StopAsync(CancellationToken ct) { _t?.Dispose(); return Task.CompletedTask; }
        public void Dispose() => _t?.Dispose();
        private async Task Tick()
        {
            var cut = DateTime.UtcNow.AddHours(-12); // start conservative
            int nulled = await _mem.NullBlobOlderThanAsync(cut);
            _log.LogInformation("[decay] nulled blobs={nulled} cutoff={cut:o}");
        }
    }
}




namespace MACKDEV.AI.Memory
{
    using System.Collections.Generic;
    using System.Threading;
    using System.Threading.Tasks;

    /// <summary>
    /// Optional capability for vector nearest-neighbor retrieval.
    /// Implemented by EfMemoryStore; IMemoryStore implementers need not implement this.
    /// </summary>
    public interface IMemoryNearest
    {
        Task<List<AIMemory>> GetNearestByEmbeddingAsync(
            float[] queryEmb,
            Modality modality,
            int topK = 16,
            long? sinceMs = null,
            float minCosine = 0.55f,
            CancellationToken ct = default);
    }
}

namespace MACKDEV.AI.Memory
{
    using System.Collections.Generic;
    using System.Threading;
    using System.Threading.Tasks;
    /// <summary>
    /// Extension method to access nearest-neighbor retrieval without changing IMemoryStore.
    /// </summary>
    public static class IMemoryStoreNearestExtensions
    {
        public static Task<List<AIMemory>> GetNearestByEmbeddingAsync(
            this IMemoryStore store,
            float[] queryEmb,
            Modality modality,
            int topK = 16,
            long? sinceMs = null,
            float minCosine = 0.55f,
            CancellationToken ct = default)
        {
            if (store is IMemoryNearest nearest)
                return nearest.GetNearestByEmbeddingAsync(queryEmb, modality, topK, sinceMs, minCosine, ct);
            // Fallback: no-op if store doesn't support nearest retrieval yet
            return Task.FromResult(new List<AIMemory>());
        }
    }
}
// (episodic retention service removed; relies on DbSets not present in this build)


namespace MACKDEV.AI.Persistence
{
    public interface IRoiHashWriter
    {
        Task UpsertAsync(string id, ulong aHash, long tsMs, CancellationToken ct = default);
    }

    public sealed class NullRoiHashWriter : IRoiHashWriter
    {
        public Task UpsertAsync(string id, ulong aHash, long tsMs, CancellationToken ct = default)
            => Task.CompletedTask;
    }

    public sealed class EfRoiHashWriter : IRoiHashWriter
    {
        private readonly IDbContextFactory<MACKAINeuronContext> _dbf;
        public EfRoiHashWriter(IDbContextFactory<MACKAINeuronContext> dbf) => _dbf = dbf;

        public async Task UpsertAsync(string id, ulong aHash, long tsMs, CancellationToken ct = default)
        {
            await using var db = await _dbf.CreateDbContextAsync(ct);
            var set = db.Set<AIMemoryHash>();
            var row = await set.FindAsync(new object[] { id }, ct);
            if (row == null)
            {
                row = new AIMemoryHash { Id = id, AHash = aHash, LastTs = tsMs };
                set.Add(row);
            }
            else
            {
                row.AHash = aHash;
                row.LastTs = tsMs;
            }
            await db.SaveChangesAsync(ct);
        }
    }
}