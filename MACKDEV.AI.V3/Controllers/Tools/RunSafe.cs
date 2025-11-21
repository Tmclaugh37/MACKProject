
using System.Collections.Concurrent;

namespace MACKDEV.Infrastructure
{
    internal static class ImageCropper
    {
        public static byte[] CropJpeg(byte[] jpeg, System.Drawing.Rectangle roi, bool clampToImage = true)
        {
            using var ms = new MemoryStream(jpeg);
            using var bmp = new System.Drawing.Bitmap(ms);

            var r = roi;
            if (clampToImage)
            {
                r.X = Math.Max(0, Math.Min(r.X, bmp.Width - 1));
                r.Y = Math.Max(0, Math.Min(r.Y, bmp.Height - 1));
                r.Width = Math.Max(1, Math.Min(r.Width, bmp.Width - r.X));
                r.Height = Math.Max(1, Math.Min(r.Height, bmp.Height - r.Y));
            }
            if (r.Width <= 0 || r.Height <= 0) return Array.Empty<byte>();

            using var dst = new System.Drawing.Bitmap(r.Width, r.Height);
            using (var g = System.Drawing.Graphics.FromImage(dst))
            {
                g.DrawImage(bmp, new System.Drawing.Rectangle(0, 0, r.Width, r.Height), r, System.Drawing.GraphicsUnit.Pixel);
            }

            using var outMs = new MemoryStream();
            var enc = GetJpegEncoder();
            if (enc != null)
            {
                var ps = new System.Drawing.Imaging.EncoderParameters(1);
                ps.Param[0] = new System.Drawing.Imaging.EncoderParameter(System.Drawing.Imaging.Encoder.Quality, 85L);
                dst.Save(outMs, enc, ps);
            }
            else
            {
                dst.Save(outMs, System.Drawing.Imaging.ImageFormat.Jpeg);
            }
            return outMs.ToArray();
        }

        private static System.Drawing.Imaging.ImageCodecInfo? GetJpegEncoder()
            => System.Drawing.Imaging.ImageCodecInfo.GetImageEncoders()
               .FirstOrDefault(c => c.MimeType.Equals("image/jpeg", StringComparison.OrdinalIgnoreCase));
    }
    public interface IHelper
    {
        bool RunSafeTryFire(string key, int minIntervalMs, Func<CancellationToken, Task> work, CancellationToken ct = default);
    }
    public sealed class Helper : IHelper
    {
        private sealed class Gate
        {
            public int InFlight;                // 0/1
            public long LastStartMs;            // last time we started
        }

        private readonly ConcurrentDictionary<string, Gate> _gates = new();
        private readonly ILogger<Helper> _log;

        public Helper(ILogger<Helper> log) => _log = log;

        public bool RunSafeTryFire(string key, int minIntervalMs, Func<CancellationToken, Task> work, CancellationToken ct = default)
        {
            if (string.IsNullOrWhiteSpace(key) || work is null) return false;

            var gate = _gates.GetOrAdd(key, _ => new Gate());
            var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();

            // prevent overlap
            if (Interlocked.CompareExchange(ref gate.InFlight, 1, 0) != 0)
                return false;

            // min-interval check
            if (now - Volatile.Read(ref gate.LastStartMs) < Math.Max(0, minIntervalMs))
            {
                Interlocked.Exchange(ref gate.InFlight, 0);
                return false;
            }

            Volatile.Write(ref gate.LastStartMs, now);

            // fire-and-forget
            _ = Task.Run(async () =>
            {
                try
                {
                    await work(ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException) { /* quiet */ }
                catch (Exception ex)
                {
                    try { _log.LogError(ex, "RunSafe '{Key}' task failed", key); }
                    catch { /* swallow logging errors */ }
                }
                finally
                {
                    Interlocked.Exchange(ref gate.InFlight, 0);
                }
            }, ct);

            return true;
        }
        // AudioWavUtils.cs

        public static class AudioWavUtils
        {
            // slices: each is 20ms PCM16 mono @16k (typically 640 bytes), but we don't assume exact length.
            public static byte[] BuildWavFrom20msSlices(IReadOnlyList<byte[]> slices)
            {
                if (slices == null || slices.Count == 0)
                    return Array.Empty<byte[]>().SelectMany(b => b).ToArray(); // empty

                int dataLen = 0;
                for (int i = 0; i < slices.Count; i++)
                    dataLen += slices[i]?.Length ?? 0;

                var wav = new byte[44 + dataLen];
                WriteWavHeaderMono16k(wav, dataLen);

                int off = 44;
                for (int i = 0; i < slices.Count; i++)
                {
                    var s = slices[i];
                    if (s == null || s.Length == 0) continue;
                    Buffer.BlockCopy(s, 0, wav, off, s.Length);
                    off += s.Length;
                }
                return wav;
            }

            private static void WriteWavHeaderMono16k(byte[] dst, int dataLen)
            {
                int sampleRate = 16000;
                short channels = 1;
                short bitsPerSample = 16;
                short blockAlign = (short)(channels * (bitsPerSample / 8));
                int byteRate = sampleRate * blockAlign;

                WriteAscii(dst, 0, "RIFF");
                WriteInt32(dst, 4, 36 + dataLen);
                WriteAscii(dst, 8, "WAVE");
                WriteAscii(dst, 12, "fmt ");
                WriteInt32(dst, 16, 16);                 // PCM fmt chunk size
                WriteInt16(dst, 20, 1);                  // PCM format
                WriteInt16(dst, 22, channels);
                WriteInt32(dst, 24, sampleRate);
                WriteInt32(dst, 28, byteRate);
                WriteInt16(dst, 32, blockAlign);
                WriteInt16(dst, 34, bitsPerSample);
                WriteAscii(dst, 36, "data");
                WriteInt32(dst, 40, dataLen);

                static void WriteAscii(byte[] b, int off, string s) { for (int i = 0; i < s.Length; i++) b[off + i] = (byte)s[i]; }
                static void WriteInt16(byte[] b, int off, short v) { b[off] = (byte)(v & 0xff); b[off + 1] = (byte)((v >> 8) & 0xff); }
                static void WriteInt32(byte[] b, int off, int v)
                {
                    b[off + 0] = (byte)(v & 0xff);
                    b[off + 1] = (byte)((v >> 8) & 0xff);
                    b[off + 2] = (byte)((v >> 16) & 0xff);
                    b[off + 3] = (byte)((v >> 24) & 0xff);
                }
            }
        }

    }

}

namespace MACKDEV.AI
{
    using System.Collections.Concurrent;
    internal static class SpeakingHelper
    {
        private static readonly ConcurrentDictionary<string, long> _seen = new();
        private const int WindowMs = 2000; // tune 1–3s

        public static bool IsRecentlyUsed(string id)
        {
            var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            if (_seen.TryGetValue(id, out var ts) && (now - ts) < WindowMs) return true;

            // opportunistic prune to keep it small
            if (_seen.Count > 1024)
            {
                foreach (var kv in _seen)
                    if (now - kv.Value >= WindowMs) _seen.TryRemove(kv.Key, out _);
            }
            return false;
        }

        public static void MarkUsed(IEnumerable<string> ids)
        {
            var now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            foreach (var id in ids)
                if (!string.IsNullOrEmpty(id)) _seen[id] = now;
        }
    }
}