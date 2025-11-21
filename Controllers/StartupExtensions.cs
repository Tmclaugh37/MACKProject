using MACKDEV.Controllers;
using MACKDEV.AI.Persistence;
using MACKDEV.Ingest;
using MACKDEV.Infrastructure;
using GraphAwareRetrieval;
namespace MACKDEV.AI
{
    using GraphAwareRetrieval;
    using Microsoft.EntityFrameworkCore;
 

    public static class StartupExtensions
    {
        public static IServiceCollection AddAiCore(this IServiceCollection services, IConfiguration cfg)
        {
            services.AddDbContextFactory<MACKAINeuronContext>(o =>
            {
                o.UseSqlServer(cfg.GetConnectionString("MACKAINeuron")); // or SQL Server
            });
            services.AddSingleton<IMemoryStore, EfMemoryStore>();

            services.AddSingleton<BatchingMemoryStore>();
            services.AddSingleton<IBatchingMemoryStore>(sp => sp.GetRequiredService<BatchingMemoryStore>());
            services.AddHostedService(sp => sp.GetRequiredService<BatchingMemoryStore>());

            services.AddSingleton<IHelper, Helper>();
            services.AddSingleton<ServerLoopLogic>();
            services.AddHostedService<ServerLoop>();
            services.AddSingleton<IJointProjector, SimpleJointProjector>();
            services.AddSingleton<Cortex>();
            services.AddScoped<IYouTubeAssetFetcher>(sp =>
            {
                var logger = sp.GetRequiredService<ILogger<YourYouTubeAssetFetcherImplementation>>();
                var baseDir = AppContext.BaseDirectory;
                var toolsDir = Path.Combine(baseDir, "tools", "ffmpeg", "win-x64");
                var ytDlp = Path.Combine(toolsDir, "yt-dlp.exe");
                var ffmpeg = Path.Combine(toolsDir, "ffmpeg.exe");
                var ffprobe = Path.Combine(toolsDir, "ffprobe.exe");
                var cookiesTxt = @"C:\secrets\cookies.txt";
                string? cookiesFromBrowser = null;
                return new YourYouTubeAssetFetcherImplementation(logger, ytDlp, ffmpeg, ffprobe, cookiesTxt, cookiesFromBrowser);
            });
            services.AddSingleton<InMemoryGraph>();
            services.AddHostedService<WorkingGraphCheckpointService>();
            services.AddSingleton<IGraphStartupBarrier, GraphStartupBarrier>();
            services.AddHostedService<MemoryRetentionService>();
            services.AddHostedService<MemoryDecayService>();
            services.AddHostedService<PredictionService>();
            services.AddSingleton<IRewardScaler, RewardScaler>();
            services.AddHostedService<SceneSummarizerService>();
            services.AddSingleton<IEdgeStore, EfEdgeStore>();
            services.AddSingleton<IBatchingEdgeStore, BatchingEdgeStore>();
            services.AddHostedService(sp => (BatchingEdgeStore)sp.GetRequiredService<IBatchingEdgeStore>());

            services.AddHostedService<GraphExplorerService>();

            services.AddSingleton<CognitiveOscillator>();

            services.AddHostedService<PlasticityService>();
            services.AddSingleton<BeliefLedger>();
            services.AddSingleton<IOcr, NullOcr>();

            services.AddSingleton<IImageEmbedder, SimpleImageEmbedder>(); // for ROI memories
                                                                          // Persist ROI memId -> aHash in DB (fallback to Null if DbContext not available)
            services.AddSingleton<IRoiHashWriter, EfRoiHashWriter>();
            //// services.AddHostedService<EpisodicRetentionService>(); // removed: service not included

            services.AddSingleton<IAudioFeatureExtractor, BasicAudioFeatureExtractor>();
            services.AddSingleton<IVideoFeatureExtractor, BasicVideoFeatureExtractor>();
            services.AddSingleton<IMultiModalEmbedder, SimpleConcatEmbedder>();


            services.AddSingleton<IMultiModalEmbedder, ConcatEmbedder256>();
            // If you already have concrete audio/video extractors in your project, keep those.
            // Otherwise, ensure Audio.cs and Vision.cs expose concrete extractors that implement the interfaces.
            services.AddSingleton<ITemporalPredictor>(_ => new EmaMomentumPredictor(beta: 0.5f));

            // Edge sink: use the real graph sink if you have one; fallback to null sink.
            services.AddSingleton<IPredictionEdgeSink, NullPredictionEdgeSink>();

            services.AddSingleton<PredictiveImagination>();
            services.AddSingleton<IPredictionEdgeSink, GraphPredictionEdgeSink>();

         /*   services.AddSingleton<IGraphFeatureProvider>(sp =>
    new SqlGraphFeatureProvider(
            cfg.GetConnectionString("MACKAINeuron"),
        new SqlGraphFeatureProviderOptions
        {
            AIMemory = "[dbo].[AIMemory]",
            AIGraphNodes = "[dbo].[AIGraphNodes]",
            AIGraphEdges = "[dbo].[AIGraphEdges]",
            AIGraphNodeStats = "[dbo].[AIGraphNodeStats]",
            RecencyHalfLife = TimeSpan.FromHours(24),
            RecentEdgeWindow = TimeSpan.FromHours(12)
        }));*/


      

            // Real vector search if you have one; otherwise keep the stub for now:

            services.AddSingleton<IGraphFeatureProvider>(sp =>
                new SqlGraphFeatureProvider(
            cfg.GetConnectionString("MACKAINeuron"), // your name
                    new SqlGraphFeatureProviderOptions
                    {
                        // tweak windows/half-life as needed
                        RecentEdgeWindow = TimeSpan.FromHours(12),
                        RecencyHalfLife = TimeSpan.FromHours(24)
                    }));

            // Graph-aware retrieval pipeline
            services.AddSingleton<IVectorSearch, NoopVectorSearch>(); // swap with your real search when ready
            //services.AddSingleton<IGraphFeatureProvider, SqlGraphFeatureProvider>();
            services.AddSingleton<IBlendedRanker, BlendedRanker>();
            services.AddSingleton<IClock, SystemClock>();
            services.AddSingleton<IWorkingSet>(sp => new WorkingSetLRU(capacity: 512)); // tune capacity
            services.AddSingleton<RetrievalService>();


            // Optional sweeper:
            services.AddHostedService<GraphWarmSweeper>();
            services.AddHostedService<NeighborhoodSweeperService>();

            services.AddSingleton<IGraphNeighborhoodExpander, SqlGraphNeighborhoodExpander>();
            services.AddSingleton<TopicSurgeService>();
            services.AddHostedService<HistoricalAudioSamplerService>(); // <-- add
            services.AddSingleton<ITopicSurge, TopicSurge>();




            return services;
        }
    }
}