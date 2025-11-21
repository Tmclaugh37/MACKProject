
namespace MACKDEV.AI
{
    public interface IAgentActuator
    {
        Task<(bool ok, string outcome)> SendAsync(string verb, object? payload, CancellationToken ct = default);
    }
}