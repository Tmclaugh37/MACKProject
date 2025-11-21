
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
    using Microsoft.EntityFrameworkCore;
    using Microsoft.EntityFrameworkCore.Storage.ValueConversion;
    using System.Text.Json;
    using Microsoft.EntityFrameworkCore.ChangeTracking;
    using System.Linq.Expressions;
    using System.Reflection.Emit;

    public sealed class MACKAINeuronContext : DbContext
    {
        public DbSet<AIMemoryHash> AIMemoryHashes { get; set; } = default!;
        public MACKAINeuronContext(DbContextOptions<MACKAINeuronContext> opts) : base(opts) { }
        public DbSet<AIMemory> AIMemory => Set<AIMemory>();
        public DbSet<AIGraphNode> AIGraphNodes => Set<AIGraphNode>();
        public DbSet<AIGraphEdge> AIGraphEdges => Set<AIGraphEdge>();
        protected override void OnModelCreating(ModelBuilder b)
        {
            b.Entity<AIMemoryHash>(b =>
            {
                b.HasKey(x => x.Id);
                b.Property(x => x.AHash).HasColumnType("decimal(20,0)").IsRequired();
                b.Property(x => x.LastTs).HasColumnType("bigint").IsRequired();
                b.HasIndex(x => x.AHash);
            });

            b.Entity<AIGraphNode>().HasKey(x => x.Id);
            b.Entity<AIGraphNode>().HasIndex(x => x.Kind);
            b.Entity<AIGraphEdge>().HasKey(x => new { x.FromId, x.ToId, x.Type });
            b.Entity<AIGraphEdge>().HasIndex(x => x.LastMs);
            b.Entity<AIGraphEdge>().HasIndex(x => x.Type);
            var jsonOpts = new JsonSerializerOptions { WriteIndented = false };

            var floatArrayConv = new ValueConverter<float[]?, string?>(
                v => v == null ? null : JsonSerializer.Serialize(v, jsonOpts),
                v => string.IsNullOrEmpty(v) ? Array.Empty<float>()
                     : (JsonSerializer.Deserialize<float[]>(v!, jsonOpts) ?? Array.Empty<float>())
            );

            // Expression-bodied lambdas (no statement bodies)
            Expression<Func<float[]?, float[]?, bool>> equals =
                (a, b) => a == b || (a != null && b != null && a.SequenceEqual(b));

            Expression<Func<float[]?, int>> hash =
                v => v == null
                    ? 0
                    : v.Aggregate(17, (h, x) => h * 31 + x.GetHashCode());

            Expression<Func<float[]?, float[]?>> snapshot =
                v => v == null ? null : v.ToArray();

            var floatArrayComp = new ValueComparer<float[]?>(equals, hash, snapshot);

            var e = b.Entity<AIMemory>();
            e.ToTable("AIMemory");
            e.HasKey(x => x.Id);

            e.Property(x => x.Embed).HasConversion(floatArrayConv);
            e.Property(x => x.Embed).Metadata.SetValueComparer(floatArrayComp);

            e.Property(x => x.RetentionScore).HasDefaultValue(0f);
            e.Property(x => x.LastAccessedMs).HasDefaultValue(0L);
            e.Property(x => x.Uses).HasDefaultValue(0);
            e.Property(x => x.Flags).HasDefaultValue(0);

            e.HasIndex(x => x.Modality);
            e.HasIndex(x => x.RetentionScore);
            e.HasIndex(x => x.LastAccessedMs);
            e.HasIndex(x => new { x.Modality, x.TsStartMs });
            e.HasIndex(x => new { x.Source, x.SourceRef, x.TsStartMs });
            e.HasIndex(x => x.ThreadId);
        }
    }
}