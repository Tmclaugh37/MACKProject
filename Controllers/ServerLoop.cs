using MACKDEV.AI;
using Microsoft.AspNetCore.SignalR;
using System.Threading.Channels;
using System.Globalization;
using MACKDEV.Infrastructure;
using System.Runtime.CompilerServices;
namespace MACKDEV.Controllers
{
    public sealed class ServerLoop : BackgroundService
    {
        private readonly ServerLoopLogic _logic;
        private readonly IHubContext<ServerHub> _hub;
        private readonly ILogger<ServerLoop> _log;

        public ServerLoop( ServerLoopLogic logic,IHubContext<ServerHub> hub,ILogger<ServerLoop> log)
        {
            _logic = logic;
            _hub = hub;
            _log = log;
        }

        protected override async Task ExecuteAsync(CancellationToken stoppingToken)
        {
            // 1) One-time initialization (safe to call once)
            try
            {
                await _logic.Init(stoppingToken); // loads model/skills, warm start
            }
            catch (Exception ex)
            {
                _log.LogError(ex, "Init failed");
                // don't return; keep trying the frame loop so you'll see logs
            }

            // 2) 60 Hz frame loop
            var timer = new PeriodicTimer(TimeSpan.FromMilliseconds(1000.0 / 60.0));
            while (!stoppingToken.IsCancellationRequested)
            { 
                try
                { 
                    await _logic.Loop(stoppingToken);
                    //while (_logic.obVisionOverlays.TryDequeue(out var ov))await _hub.Clients.Client(ov.ConnectionId).SendAsync("VisionOverlay", ov.data, stoppingToken);
                }
                catch (Exception ex)
                {
                    _log.LogError(ex, "Frame loop error");
                } 
                // Wait for next tick (cancellable)
                await timer.WaitForNextTickAsync(stoppingToken);
            }
        }

        public override async Task StopAsync(CancellationToken cancellationToken)
        {
            try
            {
                // optional: one last model/skills save on shutdown
               // await _logic.SaveModelStateAsync(cancellationToken);
                // if you have skill persistence exposed, save those here too
                // await _logic.SaveSkillsAsync(cancellationToken);

            }
            catch (Exception ex)
            {
                _log.LogWarning(ex, "StopAsync save failed");
            }
            await base.StopAsync(cancellationToken);
        }
    }
}
