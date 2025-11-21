using MACKDEV.AI.Persistence;
namespace MACKDEV.AI
{
    public sealed class ConcatEmbedder256 : IMultiModalEmbedder
    {
        public float[] Fuse(float[] a128, float[] v128)
        {
            var z = new float[256];
            if (a128 != null)
                Array.Copy(a128, 0, z, 0, Math.Min(128, a128.Length));
            if (v128 != null)
                Array.Copy(v128, 0, z, 128, Math.Min(128, v128.Length));

            // L2
            float n = 0f;
            for (int i = 0; i < 256; i++) n += z[i] * z[i];
            n = MathF.Sqrt(MathF.Max(n, 1e-8f));
            for (int i = 0; i < 256; i++) z[i] /= n;
            return z;
        }
    }

    // Fuse by concatenation + L2-norm to get a 256-D joint embedding
    // (audio 128 || video 128). Keeps it “thin” so you can swap in a trainable
    // projector later (e.g., your existing SimpleJointProjector or an MLP).
    public sealed class SimpleConcatEmbedder : IMultiModalEmbedder
    {
        public float[] Fuse(float[] audio128, float[] video128)
        {
            var a = audio128 ?? Array.Empty<float>();
            var v = video128 ?? Array.Empty<float>();

            var outVec = new float[256];
            int aLen = Math.Min(128, a.Length);
            int vLen = Math.Min(128, v.Length);

            if (aLen > 0) Array.Copy(a, 0, outVec, 0, aLen);
            if (vLen > 0) Array.Copy(v, 0, outVec, 128, vLen);

            // L2 normalize
            double s = 0;
            for (int i = 0; i < outVec.Length; i++) s += outVec[i] * outVec[i];
            s = Math.Sqrt(Math.Max(1e-20, s));
            for (int i = 0; i < outVec.Length; i++) outVec[i] = (float)(outVec[i] / s);

            return outVec;
        }
    }

    // Fuse audio+video embeddings into one 256-D joint vector
    public interface IMultiModalEmbedder
    {
        float[] Fuse(float[] audio128, float[] video128);
    }
    public interface IJointProjector
    {
        float[] ToJoint(Modality modality, ReadOnlySpan<float> embedding);
        int JointDim { get; }
    }
    public sealed class SimpleJointProjector : IJointProjector
    {
        public int JointDim => 16;

        public float[] ToJoint(Modality modality, ReadOnlySpan<float> embedding)
        {
            // 1) normalize embedding to ~unit range
            var tmp = new float[embedding.Length];
            float mean = 0f;
            for (int i = 0; i < embedding.Length; i++) mean += embedding[i];
            mean = embedding.Length > 0 ? mean / embedding.Length : 0f;

            float var = 0f;
            for (int i = 0; i < embedding.Length; i++)
            {
                float d = embedding[i] - mean;
                var += d * d;
            }
            float std = embedding.Length > 1 ? MathF.Sqrt(var / embedding.Length) : 1f;
            if (std < 1e-6f) std = 1f;
            for (int i = 0; i < embedding.Length; i++) tmp[i] = (embedding[i] - mean) / std;

            // 2) pad/truncate to 15 dims + 1 modality code = 16D
            var v = new float[JointDim];
            int copy = Math.Min(15, tmp.Length);
            Array.Copy(tmp, v, copy);

            // 3) modality code in last slot (stable, small scale)
            v[15] = modality switch
            {
                Modality.Audio => 0.25f,
                Modality.Image => 0.50f,
                Modality.Video => 0.75f,
                _ => 0.0f
            };

            return v;
        }
    }
}
