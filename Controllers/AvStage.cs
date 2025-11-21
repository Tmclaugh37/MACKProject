

namespace MACKDEV.AI
{
    public sealed record AvAudio(int SampleRate, long PtsMs, short[] Pcm16);
    public sealed record AvVideo(int Width, int Height, long PtsMs, byte[] Jpeg);

   
    public class AvStage
    {
        private readonly object _lock = new();
        private AvAudio? _audio;
        private AvVideo? _video;

        private static long Align20ms(long tsMs) => tsMs - (tsMs % 20);

        public void StageAudio(AvAudio a) { lock (_lock) { _audio = a; } }
        public void StageVideo(AvVideo v) { lock (_lock) { _video = v; } }

        public bool TryGetLatestAligned(out AvAudio audio, out AvVideo video, int toleranceMs = 100)
        {
            lock (_lock)
            {
                if (_audio is { } a && _video is { } v)
                {
                    var a20 = Align20ms(a.PtsMs);
                    var v20 = Align20ms(v.PtsMs);
                    if (Math.Abs(a20 - v20) <= toleranceMs)
                    {
                        audio = a;
                        video = v;
                        return true;
                    }
                }
            }
            audio = null!;
            video = null!;
            return false;
        }
        public (AvAudio? audio, AvVideo? video) PeekLatest()
        {
            lock (_lock) { return (_audio, _video); }
        }
    }
}
