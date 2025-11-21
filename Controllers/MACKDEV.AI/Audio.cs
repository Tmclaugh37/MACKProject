

namespace MACKDEV.AI
{ // Minimal, dependency-free log-mel extractor + 128D embedding.
    // Notes:
    // - Uses naive DFT (fast enough for 20–30ms windows).
    // - 64 mel bands; 128D = [mean(64); var(64)] across time.
    public sealed class BasicAudioFeatureExtractor : IAudioFeatureExtractor
    {
        private const int DefaultNfft = 512;   // covers 16kHz with decent resolution
        private const int NumMels = 64;

        public AudioFeatures Extract(float[] monoPcm, int sampleRate, TimeSpan window, TimeSpan hop)
        {
            if (monoPcm == null || monoPcm.Length == 0) throw new ArgumentException("Empty audio.");
            if (sampleRate <= 0) throw new ArgumentOutOfRangeException(nameof(sampleRate));

            int winSize = Math.Max(1, (int)Math.Round(sampleRate * window.TotalSeconds));
            int hopSize = Math.Max(1, (int)Math.Round(sampleRate * hop.TotalSeconds));
            int nfft = NextPow2(Math.Max(DefaultNfft, winSize));
            int numFrames = 1 + Math.Max(0, (monoPcm.Length - winSize) / hopSize);
            if (numFrames <= 0) numFrames = 1;

            var hann = Hann(winSize);
            var melFb = BuildMelFilterbank(sampleRate, nfft, NumMels);

            var logMel = new float[numFrames, NumMels];

            var frameBuf = new float[winSize];
            var powSpec = new float[nfft / 2 + 1];

            for (int t = 0; t < numFrames; t++)
            {
                int start = t * hopSize;
                // frame + window
                for (int i = 0; i < winSize; i++)
                {
                    int idx = start + i;
                    float s = (idx < monoPcm.Length) ? monoPcm[idx] : 0f;
                    frameBuf[i] = s * hann[i];
                }

                // power spectrum (naive DFT)
                PowerSpectrumNaive(frameBuf, nfft, powSpec);

                // mel energies
                for (int m = 0; m < NumMels; m++)
                {
                    double e = 0.0;
                    var filt = melFb[m];
                    for (int b = 0; b < filt.Count; b++)
                    {
                        var (bin, w) = filt[b];
                        e += powSpec[bin] * w;
                    }
                    // log10(1 + energy) for stability
                    logMel[t, m] = (float)Math.Log10(1.0 + e);
                }
            }

            // mean/var over time ⇒ 128 dims
            var mean = new float[NumMels];
            var varc = new float[NumMels];
            for (int m = 0; m < NumMels; m++)
            {
                double acc = 0, acc2 = 0;
                for (int t = 0; t < numFrames; t++)
                {
                    float v = logMel[t, m];
                    acc += v;
                    acc2 += v * v;
                }
                double mu = acc / numFrames;
                double vv = Math.Max(1e-12, acc2 / numFrames - mu * mu);
                mean[m] = (float)mu;
                varc[m] = (float)vv;
            }

            // Pack embedding: [mean; var] then L2 normalize
            var emb = new float[NumMels * 2];
            Array.Copy(mean, 0, emb, 0, NumMels);
            Array.Copy(varc, 0, emb, NumMels, NumMels);
            L2NormalizeInPlace(emb);

            return new AudioFeatures
            {
                LogMel = logMel,
                Embedding128 = emb,
                SampleRate = sampleRate,
                Window = window,
                Hop = hop
            };
        }

        private static void L2NormalizeInPlace(float[] v)
        {
            double s = 0;
            for (int i = 0; i < v.Length; i++) s += v[i] * v[i];
            s = Math.Sqrt(Math.Max(s, 1e-20));
            for (int i = 0; i < v.Length; i++) v[i] = (float)(v[i] / s);
        }

        private static int NextPow2(int n)
        {
            int p = 1;
            while (p < n) p <<= 1;
            return p;
        }

        private static float[] Hann(int n)
        {
            var w = new float[n];
            if (n == 1) { w[0] = 1f; return w; }
            for (int i = 0; i < n; i++)
            {
                w[i] = (float)(0.5 - 0.5 * Math.Cos(2 * Math.PI * i / (n - 1)));
            }
            return w;
        }

        private static void PowerSpectrumNaive(float[] frame, int nfft, float[] powOut)
        {
            // Zero-pad to nfft
            var x = new double[nfft];
            for (int i = 0; i < frame.Length; i++) x[i] = frame[i];

            int half = nfft / 2;
            for (int k = 0; k <= half; k++)
            {
                double re = 0, im = 0;
                for (int n = 0; n < nfft; n++)
                {
                    double ang = -2.0 * Math.PI * k * n / nfft;
                    re += x[n] * Math.Cos(ang);
                    im += x[n] * Math.Sin(ang);
                }
                powOut[k] = (float)(re * re + im * im);
            }
        }

        private static double HzToMel(double f) => 2595.0 * Math.Log10(1.0 + f / 700.0);
        private static double MelToHz(double m) => 700.0 * (Math.Pow(10.0, m / 2595.0) - 1.0);

        // Returns one triangular filter per mel band: list of (fftBin, weight)
        private static List<(int bin, float w)>[] BuildMelFilterbank(int sampleRate, int nfft, int numMels)
        {
            int numBins = nfft / 2 + 1;
            double fMin = 0;
            double fMax = sampleRate / 2.0;

            double mMin = HzToMel(fMin);
            double mMax = HzToMel(fMax);
            double mStep = (mMax - mMin) / (numMels + 1);

            var melCenters = new double[numMels + 2];
            for (int i = 0; i < melCenters.Length; i++)
                melCenters[i] = mMin + i * mStep;

            var hzCenters = new double[melCenters.Length];
            for (int i = 0; i < hzCenters.Length; i++)
                hzCenters[i] = MelToHz(melCenters[i]);

            var binCenters = new int[hzCenters.Length];
            for (int i = 0; i < binCenters.Length; i++)
                binCenters[i] = (int)Math.Floor((nfft + 1) * hzCenters[i] / sampleRate);

            var filters = new List<(int bin, float w)>[numMels];
            for (int m = 0; m < numMels; m++)
            {
                filters[m] = new List<(int bin, float w)>(64);
                int left = binCenters[m];
                int center = binCenters[m + 1];
                int right = binCenters[m + 2];

                for (int k = Math.Max(left, 0); k < Math.Min(right, numBins); k++)
                {
                    float w;
                    if (k < center && center > left)
                        w = (float)((k - left) / Math.Max(1.0, (center - left)));
                    else if (k > center && right > center)
                        w = (float)((right - k) / Math.Max(1.0, (right - center)));
                    else if (k == center) w = 1f;
                    else w = 0f;
                    if (w > 0f) filters[m].Add((k, w));
                }
            }
            return filters;
        }
    }
    public sealed class AudioFeatures
    {
        public float[,] LogMel { get; init; }           // [numFrames, numMels]
        public float[] Embedding128 { get; init; } = Array.Empty<float>();
        public int SampleRate { get; init; }
        public TimeSpan Window { get; init; }
        public TimeSpan Hop { get; init; }
    }

    public interface IAudioFeatureExtractor
    {
        // Input: raw mono PCM (amplitude in [-1,1]), fs, window/hop
        // Output: log-mel spectrogram + a 128-D embedding
        AudioFeatures Extract(float[] monoPcm, int sampleRate, TimeSpan window, TimeSpan hop);
    }
    public interface IAudioEmbedder
    {
        // Embeds a batched ~1s window represented by its constituent 20ms frames (PCM16 @ 16kHz little-endian)
        ValueTask<float[]> EmbedWindowAsync(IReadOnlyList<ReadOnlyMemory<byte>> framesLe16, int sampleRate, CancellationToken ct = default);
    }
  

    public sealed class AudioUnit
    {
        public long TsStartMs { get; init; }
        public long TsEndMs { get; init; }
        public int SampleRate { get; init; } = 16000;
        public short[] Pcm16 { get; init; } = Array.Empty<short>();
        public Prosody Prosody { get; init; }
        public string? SourceRef { get; init; }
        public AudioUnit CloneWithoutPcm() => new AudioUnit
        {
            TsStartMs = TsStartMs,
            TsEndMs = TsEndMs,
            Prosody = Prosody,
            SourceRef = SourceRef,
            // copy whatever else is relevant…
            Pcm16 = Array.Empty<short>()
        };
    }

    public static class AudioUtils
    {
        public static float[] ToFloat(short[] pcm16)
        {
            var n = pcm16?.Length ?? 0;
            var f = new float[n];
            for (int i = 0; i < n; i++) f[i] = pcm16[i] / 32768f;
            return f;
        }
        public static short[] FromFloat(float[] x)
        {
            var n = x?.Length ?? 0;
            var s = new short[n];
            for (int i = 0; i < n; i++)
            {
                var v = Math.Max(-1f, Math.Min(1f, x[i]));
                s[i] = (short)Math.Round(v * 32767f);
            }
            return s;
        }
        public static float Rms(float[] x, int i0, int i1)
        {
            i0 = Math.Max(0, i0); i1 = Math.Min(x.Length, i1);
            double e = 0; int c = 0;
            for (int i = i0; i < i1; i++) { var v = x[i]; e += v * v; c++; }
            return c > 0 ? (float)Math.Sqrt(e / c) : 0f;
        }
        public static float Zcr(float[] x, int i0, int i1)
        {
            i0 = Math.Max(0, i0); i1 = Math.Min(x.Length, i1);
            if (i1 - i0 <= 1) return 0f;

            int c = 0; float prev = x[i0]; // <-- use first sample
            for (int i = i0 + 1; i < i1; i++)
            {
                float v = x[i];
                if ((v >= 0 && prev < 0) || (v < 0 && prev >= 0)) c++;
                prev = v;
            }
            return (float)c / (i1 - i0 - 1);
        }
        public static float PitchHzAutoCorr(float[] x, int sr)
        {
            // Simple autocorrelation-based pitch estimator in 70..300 Hz
            int minLag = Math.Max(1, sr / 300);
            int maxLag = Math.Max(minLag + 1, sr / 70);
            double best = 0.0; int bestLag = -1;
            for (int lag = minLag; lag <= maxLag; lag++)
            {
                double s = 0, e0 = 0, e1 = 0;
                for (int i = 0; i + lag < x.Length; i++)
                {
                    var a = x[i]; var b = x[i + lag];
                    s += a * b; e0 += a * a; e1 += b * b;
                }
                var denom = Math.Sqrt(e0 * e1) + 1e-9;
                var r = s / denom;
                if (r > best) { best = r; bestLag = lag; }
            }
            if (bestLag <= 0) return 0f;
            return sr / (float)bestLag;
        }
        public static float Cosine(float[] a, float[] b)
        {
            if (a == null || b == null || a.Length == 0 || b.Length == 0 || a.Length != b.Length) return 0f;
            double dot = 0, na = 0, nb = 0;
            for (int i = 0; i < a.Length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
            var d = Math.Sqrt(na) * Math.Sqrt(nb) + 1e-9;
            return (float)(dot / d);
        }
    }

    public static class AudioEmbed
    {
        // Produce a compact 16-D embedding from a voiced unit
        public static float[] Compute(short[] pcm16, int sampleRate)
        {
            var x = AudioUtils.ToFloat(pcm16);
            if (x.Length == 0) return new float[16];
            // Window into 20ms frames → compute simple band energies (tri-band), centroid, bw, zcr, rms, pitch
            int hop = Math.Max(1, sampleRate / 100);   // 10ms hop
            int win = Math.Max(hop, sampleRate / 50);  // 20ms win
            var feats = new List<float>();
            for (int i = 0; i + win <= x.Length && feats.Count < 8; i += hop * 2) // take up to 8 slices
            {
                var rms = AudioUtils.Rms(x, i, i + win);
                var zcr = AudioUtils.Zcr(x, i, i + win);
                // crude spectral centroid via difference energy
                double centroid = 0, total = 1e-9;
                for (int j = i + 1; j < i + win; j++)
                {
                    var dv = Math.Abs(x[j] - x[j - 1]);
                    centroid += dv * j; total += dv;
                }
                feats.Add((float)(centroid / Math.Max(1, total * x.Length)));
                feats.Add(rms);
                feats.Add(zcr);
            }
            // pad/trim to 15 dims, last dim = global pitch
            while (feats.Count < 15) feats.Add(0f);
            feats = feats.Take(15).ToList();
            var pitch = AudioUtils.PitchHzAutoCorr(x, sampleRate);
            feats.Add(pitch / 300f);
            return feats.ToArray();
        }

        public static Prosody ComputeProsody(short[] pcm16, int sr)
        {
            var x = AudioUtils.ToFloat(pcm16);
            var pitch = AudioUtils.PitchHzAutoCorr(x, sr);
            var rms = AudioUtils.Rms(x, 0, x.Length);
            var zcr = AudioUtils.Zcr(x, 0, x.Length);
            // simple "rate" by env peaks over duration
            float prevEnv = 0; int peaks = 0;
            int hop = Math.Max(1, sr/ 100);
            int win = Math.Max(1, sr/ 50);
            for (int i = 0; i + win <= x.Length; i += hop)
            {
                double e = 0; int c = 0;
                for (int j = i; j < i + win; j++) { var s = x[j]; e += s * s; c++; }
                float env = (float)Math.Sqrt(e / Math.Max(1, c));
                if (env > prevEnv * 1.25f && env > 0.02f) peaks++;
                prevEnv = env;
            }
            float durationSec = x.Length / (float)sr;
            float rate = durationSec > 0 ? peaks / durationSec : 0f;
            return new Prosody((float)pitch, AudioUtils.Rms(x, 0, x.Length), zcr, rate);
        }
    }

    public static class AudioUnitizer
    {
        /// <summary>
        /// Segment audio into 50–250ms voiced units using simple energy-based VAD.
        /// </summary>
        public static List<AudioUnit> Segment(AvAudio aud)
        {
            var sr = aud.SampleRate;
            var x = AudioUtils.ToFloat(aud.Pcm16);
            var units = new List<AudioUnit>();
            if (x.Length == 0) return units;

            int frame = Math.Max(1, sr/ 100); // 10ms
            int minLen = Math.Max(1, sr/ 20); // 50ms
            int maxLen = Math.Max(1, sr/ 4);  // 250ms

            float global = AudioUtils.Rms(x, 0, x.Length);
            float thr = MathF.Max(0.015f, 0.6f * global); // floor ~-36 dBFS at 16-bit

            int i = 0;
            while (i < x.Length)
            {
                // find start above threshold
                while (i < x.Length && Math.Abs(x[i]) < thr * 0.5f) i++;
                int j = i + minLen;
                if (j > x.Length) break;
                // grow until energy drops or reach maxLen
                // AFTER (safe bound + clamp)
                int jBound = Math.Min(i + maxLen, x.Length);
                while (j < jBound)
                {
                    var e = AudioUtils.Rms(x, j - frame, j);
                    if (e < thr * 0.5f) break;
                    j += frame;
                }
                j = Math.Min(j, jBound); // <-- clamp to avoid overshoot

                if (j - i >= minLen)
                {
                    int segLen = Math.Min(j - i, x.Length - i); // double-safety
                    if (segLen >= minLen)
                    {
                        var seg = new float[segLen];
                        Array.Copy(x, i, seg, 0, segLen);
                        var pcm = AudioUtils.FromFloat(seg);
                        var pros = AudioEmbed.ComputeProsody(pcm, sr);
                        long startMs = aud.PtsMs + (long)Math.Round(1000.0 * i / sr);
                        long endMs = aud.PtsMs + (long)Math.Round(1000.0 * (i + segLen) / sr);
                        units.Add(new AudioUnit { TsStartMs = startMs, TsEndMs = endMs, SampleRate = sr, Pcm16 = pcm, Prosody = pros });
                    }
                }
                i = j + frame;
            }
            return units;
        }
    }
}



namespace MACKDEV.AI
{
    using System;
    using System.Linq;


    public static class AudioEmbedV2
    {
        // 32‑D per unit: [13 MFCC] + [13 Δ] + [6 pooled prosody/extras]
        // Prosody extras: pitch, rms, zcr, bandE (3)
        public static float[] Compute(short[] pcm16, int sr)
        {
            var x = AudioUtils.ToFloat(pcm16);
            if (x.Length == 0) return new float[32];


            // Frame @ 25 ms, hop 10 ms (standard-ish)
            int win = Math.Max(1, sr / 40);
            int hop = Math.Max(1, sr / 100);
            int nFrames = 1 + Math.Max(0, (x.Length - win) / hop);
            if (nFrames <= 0) return new float[32];

            // Pre‑emphasis
            var xp = new float[x.Length];
            float a = 0.97f; xp[0] = x[0];
            for (int i = 1; i < x.Length; i++) xp[i] = x[i] - a * x[i - 1];


            // Hamming window
            var ham = new float[win];
            for (int i = 0; i < win; i++) ham[i] = 0.54f - 0.46f * (float)Math.Cos(2 * Math.PI * i / Math.Max(1, win - 1));


            // Cheap power spectrum via real FFT length=nextPow2(win)
            int nfft = 1; while (nfft < win) nfft <<= 1;


            // Build ~26 mel filter bank
            int nMel = 26;
            var melFb = MelBank(sr, nfft, nMel, 300, 8000);


            // Per‑frame MFCC(13)
            var mfccFrames = new float[nFrames][];
            var powSpec = new double[nfft / 2 + 1];
            var re = new double[nfft];
            var im = new double[nfft];


            for (int f = 0; f < nFrames; f++)
            {
                int i0 = f * hop;
                int i1 = Math.Min(i0 + win, xp.Length);
                Array.Clear(re, 0, nfft);
                Array.Clear(im, 0, nfft);

                int copyLen = Math.Min(win, i1 - i0);
                for (int i = 0; i < copyLen; i++)
                    re[i] = xp[i0 + i] * ham[i];
                // remainder of re[] is already zero-padded
                // in‑place FFT (Cooley‑Tukey, radix‑2)
                FFT(re, im);
                for (int k = 0; k <= nfft / 2; k++) powSpec[k] = (re[k] * re[k] + im[k] * im[k]);


                // Mel energies
                var melE = new double[nMel];
                for (int m = 0; m < nMel; m++)
                {
                    double s = 0; var fb = melFb[m];
                    for (int k = fb.k0; k <= fb.k1; k++) s += fb.w[k - fb.k0] * powSpec[k];
                    melE[m] = Math.Max(1e-12, s);
                }


                // Log & DCT → MFCC 13
                for (int m = 0; m < nMel; m++) melE[m] = Math.Log(melE[m]);
                var c = DctType2(melE, 13);
                mfccFrames[f] = c.Select(v => (float)v).ToArray();
            }


            // Δ and ΔΔ (simple finite diff over time)
            float[] Pool(float[][] frames)
            {
                // mean + variance per coefficient (optional: we’ll do mean only for compactness)
                var mean = new float[frames[0].Length];
                for (int f = 0; f < frames.Length; f++)
                    for (int j = 0; j < mean.Length; j++) mean[j] += frames[f][j];
                for (int j = 0; j < mean.Length; j++) mean[j] /= Math.Max(1, frames.Length);
                return mean;
            }


            float[][] del = new float[mfccFrames.Length][];
            float[][] del2 = new float[mfccFrames.Length][];
            for (int f = 0; f < mfccFrames.Length; f++)
            {
                var prev = mfccFrames[Math.Max(0, f - 1)];
                var next = mfccFrames[Math.Min(mfccFrames.Length - 1, f + 1)];
                var d = new float[prev.Length];
                var a2 = new float[prev.Length];
                for (int j = 0; j < d.Length; j++)
                {
                    d[j] = 0.5f * (next[j] - prev[j]);
                    a2[j] = next[j] - 2 * mfccFrames[f][j] + prev[j];
                }
                del[f] = d; del2[f] = a2;
            }


            var c0 = Pool(mfccFrames); // 13
            var c1 = Pool(del); // 13


            // Prosody extras (6):
            var pros = AudioEmbed.ComputeProsody(pcm16, sr);
            var rms = pros.EnergyRms; var zcr = pros.Zcr; var pitch = pros.PitchHz / 300f;
            // quick & cheap 3‑band energy (low/mid/high)
            (float low, float mid, float high) = TriBandEnergies(x, sr);


            var out32 = new float[32];
            Array.Copy(c0, 0, out32, 0, 13);
            Array.Copy(c1, 0, out32, 13, 13);
            out32[26] = pitch; out32[27] = rms; out32[28] = zcr; out32[29] = low; out32[30] = mid; out32[31] = high;
            return out32;
        }


        private static (float low, float mid, float high) TriBandEnergies(float[] x, int sr)
        {
            // rectangular FIRs with naive decims – good enough for salience
            double el = 0, em = 0, eh = 0; int n = x.Length;
            for (int i = 1; i < n; i++)
            {
                var dv = Math.Abs(x[i] - x[i - 1]); // edge energy proxy ~frequency
                el += dv * (i % 6 == 0 ? 1 : 0); // ~<1.3k
                em += dv * (i % 3 == 0 ? 1 : 0); // ~mid
                eh += dv; // broadband
            }
            double t = Math.Max(1, n);
            return ((float)(el / t), (float)(em / t), (float)(eh / t));
        }


        // --- tiny DSP helpers (FFT, Mel bank, DCT) ---
        private static void FFT(double[] re, double[] im)
        {
            int n = re.Length;
            // bit‑reverse
            int j = 0; for (int i = 0; i < n; i++) { if (i < j) { (re[i], re[j]) = (re[j], re[i]); (im[i], im[j]) = (im[j], im[i]); } int m = n >> 1; while (m >= 1 && j >= m) { j -= m; m >>= 1; } j += m; }
            for (int m = 1; m < n; m <<= 1)
            {
                double ang = -Math.PI / m; double wpr = Math.Cos(ang), wpi = Math.Sin(ang);
                for (int k = 0; k < n; k += (m << 1))
                {
                    double wr = 1, wi = 0;
                    for (int i = 0; i < m; i++)
                    {
                        int j2 = k + i + m;
                        double tr = wr * re[j2] - wi * im[j2];
                        double ti = wr * im[j2] + wi * re[j2];
                        re[j2] = re[k + i] - tr; im[j2] = im[k + i] - ti;
                        re[k + i] += tr; im[k + i] += ti;
                        double wr2 = wr * wpr - wi * wpi; wi = wr * wpi + wi * wpr; wr = wr2;
                    }
                }
            }
        }
        private static (int k0, int k1, double[] w)[] MelBank(int sr, int nfft, int nMel, int fmin, int fmax)
        {
            double HzToMel(double hz) => 2595.0 * Math.Log10(1 + hz / 700.0);
            double MelToHz(double mel) => 700.0 * (Math.Pow(10, mel / 2595.0) - 1);
            var m0 = HzToMel(fmin); var m1 = HzToMel(Math.Min(fmax, sr / 2));
            var centers = Enumerable.Range(0, nMel + 2).Select(i => m0 + i * (m1 - m0) / (nMel + 1)).Select(MelToHz).ToArray();
            var bins = centers.Select(hz => (int)Math.Round(hz / sr * nfft)).ToArray();
            var fb = new (int k0, int k1, double[] w)[nMel];
            for (int m = 0; m < nMel; m++)
            {
                int kL = bins[m], kC = bins[m + 1], kR = bins[m + 2];
                int k0 = Math.Max(0, kL), k1 = Math.Min(nfft / 2, kR);
                var w = new double[Math.Max(0, k1 - k0 + 1)];
                for (int k = k0; k <= k1; k++)
                {
                    double val = k <= kC ? (k - kL) / Math.Max(1.0, kC - kL) : (kR - k) / Math.Max(1.0, kR - kC);
                    if (val < 0) val = 0; w[k - k0] = val;
                }
                fb[m] = (k0, k1, w);
            }
            return fb;
        }
        private static double[] DctType2(double[] v, int take)
        {
            int N = v.Length; var outv = new double[take];
            for (int k = 0; k < take; k++)
            {
                double s = 0; for (int n = 0; n < N; n++) s += v[n] * Math.Cos(Math.PI * k * (2 * n + 1) / (2 * N));
                outv[k] = s / Math.Sqrt(N);
            }
            return outv;
        }
    }
}