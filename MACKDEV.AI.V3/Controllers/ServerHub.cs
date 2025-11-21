using Microsoft.AspNetCore.SignalR;

namespace MACKDEV
{
    public class ServerHub : Hub
    {
        private readonly ILogger<ServerHub> _logger;
        private readonly IServiceProvider serviceProvider;
        private readonly ServerLoopLogic SLL;
        public ServerHub(ServerLoopLogic SLL,IServiceProvider serviceProvider,ILogger<ServerHub> logger)
        {
            _logger = logger;
            this.serviceProvider = serviceProvider;
            this.SLL = SLL;
        }
        public override async Task OnConnectedAsync()
        {
            SLL.SetClient(Context.ConnectionId, 1);
            //SLL.ResetAvSession();
            await base.OnConnectedAsync();
        }

        public override async Task OnDisconnectedAsync(Exception? exception)
        {
            SLL.SetClient(Context.ConnectionId, 0);
            await base.OnDisconnectedAsync(exception);
        }

        public Task ResetAvSessionx()
        {
            SLL.ResetAvSession();
            return Task.CompletedTask;
        }
        public Task AudB(AudioP[] batch)
        {
            foreach (var p in batch)
                SLL.IngestAudioLean(p.Sid != 0 ? p : p with { Sid = SLL.AvSessionId }, "client");
            return Task.CompletedTask;
        }
        public Task Vid(VideoP p)
        {
            SLL.IngestVideoLean(p.Sid != 0 ? p : p with { Sid = SLL.AvSessionId }, "client");
            return Task.CompletedTask;
        }
        public async Task SetIngestState(string status)
        {
            _logger.LogInformation($"STATESET:{status}");
            SLL.SetIngestState(status);

            // Tell clients to flush playback and adopt the new session id
            await Clients.All.SendAsync("AvReset", new { sid = SLL.AvSessionId, t0 = ServerLoopLogic.NowMs() });

            if (string.Equals(status, "client", StringComparison.OrdinalIgnoreCase))
                await Clients.Caller.SendAsync("RebaseCapture");  // keep your existing capture T0 rebase
        }
   
        public Task MuxStats()
        {
            var s = ServerLoopLogic._muxer.GetStats();
            var latest = s.latestMedia == long.MinValue ? -1 : s.latestMedia;
            _logger.LogDebug($"[MUX] now={s.now} latestMedia={s.latestMedia} next={s.nextAnchor} aOut={s.aOut} vOut={s.vOut}");
            return Clients.Caller.SendAsync("MuxStats", new { s.now, latestMedia = latest, s.nextAnchor, s.aOut, s.vOut });
        }
        public Task SetSourcePlaybackToClient(bool on)
        {
            SLL.SetSourcePlaybackToClient(on);
            return Task.CompletedTask;
        }
        public Task SkipCurrent()
        {
            SLL.SkipYouTube();
            return Task.CompletedTask;
        }
        public sealed class ClientAudioStatusDto
        {
            public int bufferedMs { get; set; }
            public double queueSec { get; set; }
            public int decodeLagMs { get; set; }
            public long tsMs { get; set; }
        }
        public Task ClientAudioStatus(ClientAudioStatusDto s)
        {

            _logger.LogDebug(
                "HUB: ClientAudioStatus conn={Conn} bufferedMs={Buffered} queueSec={Queue} decodeLagMs={Lag} ts={Ts}",
                Context.ConnectionId, s?.bufferedMs, s?.queueSec, s?.decodeLagMs, s?.tsMs
            );
            return Task.CompletedTask; // no result needed
        }
    }
}

