using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;

namespace MACKDEV
{
    public interface IAudioCodec
    {
        long[,] Encode(float[] mono24k);
        float[] Decode(long[,] tokens);
        // debug: reconstruct from input features (skips VQ)
        float[] Debug_ReconstructFromInput_NoVQ(float[] mono24k);
    }

    public static class AudioResampler
    {
        public static float[] To24k(float[] pcm, int srcRate)
            => ToRate(pcm, srcRate, 24000);

        public static float[] ToRate(float[] pcm, int srcRate, int dstRate)
        {
            if (srcRate == dstRate) return pcm ?? Array.Empty<float>();
            if (pcm == null || pcm.Length == 0) return Array.Empty<float>();

            double ratio = (double)dstRate / srcRate;
            int T = (int)Math.Round(pcm.Length * ratio);
            var y = new float[T];

            // 16-tap windowed-sinc (Blackman) low-pass at Nyquist of min(src,dst)
            int taps = 16;
            double fc = 0.5 * Math.Min(srcRate, dstRate) / srcRate;
            double a0 = 0.42, a1 = 0.5, a2 = 0.08;

            for (int i = 0; i < T; i++)
            {
                double x = i / ratio;
                int ix = (int)Math.Floor(x);
                double sum = 0, wsum = 0;
                for (int k = -taps; k <= taps; k++)
                {
                    int j = ix + k;
                    if ((uint)j >= (uint)pcm.Length) continue;
                    double u = x - j;
                    double sinc = (u == 0) ? 1.0 : Math.Sin(2 * Math.PI * fc * u) / (Math.PI * u);
                    double n = (double)(k + taps) / (2 * taps);
                    double win = a0 - a1 * Math.Cos(2 * Math.PI * n) + a2 * Math.Cos(4 * Math.PI * n);
                    sum += win * sinc * pcm[j];
                    wsum += win * Math.Abs(sinc);
                }
                y[i] = (float)(wsum > 1e-12 ? sum / wsum : 0.0);
            }
            return y;
        }
    }

    public sealed class MelVqGriffinLimCodec : IAudioCodec, IDisposable
    {
        // Public tweakables
        private readonly int _sampleRate;         // 24000
        private readonly int _nFft;               // 512
        private readonly int _hop;                // 192
        private readonly int _melBands;           // 64 (start stable; move to 96 later)
        private readonly int _codebookSize;       // 256
        private readonly int _griffinLimIters;    // 80
        private readonly bool _trainDuringEncode; // training (auto-freezes)

        // Internals
        private readonly double[] _window;        // Hann
        private readonly double[,] _melFB;        // [M, Bins]
        private readonly double[,] _melPinvB_M;   // [Bins, M] Tikhonov pseudo-inverse
        private readonly Complex[] _fftTwiddles;
        private readonly int[] _bitrev;
        private readonly object _lock = new();
        private readonly Random _rng;

        // 2-book residual VQ (z-space)
        private readonly int _nBooks = 2;
        private readonly float[,,] _centroidsB;   // [book, K, M]
        private readonly long[,] _countsB;      // [book, K]
        private bool _primedBooks;

        // Per-band z-norm stats (EMA) + freeze
        private readonly double[] _mu;     // [M]
        private readonly double[] _sigma;  // [M]
        private long _normFramesSeen;
        private long _autoFreezeNormFrames = 0;
        private bool _normFrozen;

        // Training freeze
        private long _framesSeen;
        private long _autoFreezeFrames = 0;
        private bool _isTraining;
        public void SetAutoFreezeAfterFrames(long frames) => _autoFreezeFrames = Math.Max(0, frames);
        public void FreezeTraining() => _isTraining = false;
        public bool IsTraining => _isTraining;
        public long FramesSeen => _framesSeen;

        public void SetAutoFreezeNormAfterFrames(long frames) => _autoFreezeNormFrames = Math.Max(0, frames);
        public void FreezeNormalization() => _normFrozen = true;

        public MelVqGriffinLimCodec(
            int sampleRate = 24000,
            int nFft = 512,
            int hop = 192,
            int melBands = 64,
            int codebookSize = 256,
            int griffinLimIters = 80,
            bool trainDuringEncode = true,
            int seed = 42)
        {
            if (!IsPowerOfTwo(nFft)) throw new ArgumentException("nFft must be power of two");
            if (hop <= 0 || hop > nFft) throw new ArgumentException("hop must be in (0, nFft]");

            _sampleRate = sampleRate;
            _nFft = nFft;
            _hop = hop;
            _melBands = melBands;
            _codebookSize = codebookSize;
            _griffinLimIters = Math.Max(8, griffinLimIters);
            _trainDuringEncode = trainDuringEncode;
            _rng = new Random(seed);

            _window = Hann(_nFft);
            _melFB = BuildMelFilterbank(_sampleRate, _nFft, _melBands, 80.0, _sampleRate * 0.5 * 0.97);
            _melPinvB_M = BuildMelPseudoInverse(_melFB, 1e-3);
            (_fftTwiddles, _bitrev) = PrecomputeFftTables(_nFft);

            _centroidsB = new float[_nBooks, _codebookSize, _melBands];
            _countsB = new long[_nBooks, _codebookSize];
            for (int b = 0; b < _nBooks; b++)
                for (int k = 0; k < _codebookSize; k++)
                    for (int m = 0; m < _melBands; m++)
                        _centroidsB[b, k, m] = (float)((_rng.NextDouble() - 0.5) * 0.05);

            _mu = new double[_melBands];
            _sigma = Enumerable.Repeat(1.0, _melBands).ToArray();

            _isTraining = trainDuringEncode;
        }

        // ========== Public API ==========
        public float[] Debug_ReconstructFromStftOnly(float[] mono24k)
        {
            if (mono24k == null || mono24k.Length == 0) return Array.Empty<float>();
            mono24k = PreEmphasis(mono24k, 0.97f);
            var mag = StftMagnitude(mono24k, _nFft, _hop, _window);
            var y = FastGriffinLim(mag, _nFft, _hop, _window, _griffinLimIters, 0.99, _rng, _fftTwiddles, _bitrev);
            var yPre = y.Select(v => (float)v).ToArray();
            var yPost = DeEmphasis(yPre, 0.97f);
            float max = Math.Max(1e-6f, yPost.Select(MathF.Abs).Max());
            for (int i = 0; i < yPost.Length; i++) yPost[i] = Math.Clamp(yPost[i] / max, -1f, 1f);
            return yPost;
        }
        public long[,] Encode(float[] mono24k)
        {
            mono24k = PreEmphasis(mono24k, 0.97f);
            if (mono24k == null || mono24k.Length == 0) return new long[0, 0];

            var mag = StftMagnitude(mono24k, _nFft, _hop, _window);
            var power = SquareElements(mag);
            var melLog = ApplyFilterbank(power, _melFB);
            LogInPlace(melLog, 1e-8);

            int T = melLog.GetLength(0), M = _melBands;

            // Update EMA stats unless frozen
            var mean = new double[M]; var varr = new double[M];
            for (int m = 0; m < M; m++)
            {
                double s = 0, s2 = 0; for (int t = 0; t < T; t++) { double v = melLog[t, m]; s += v; s2 += v * v; }
                mean[m] = s / Math.Max(1, T);
                varr[m] = Math.Max(1e-6, s2 / Math.Max(1, T) - mean[m] * mean[m]);
            }
            if (!_normFrozen)
            {
                double a = 0.05;
                for (int m = 0; m < M; m++)
                {
                    _mu[m] = (1 - a) * _mu[m] + a * mean[m];
                    _sigma[m] = Math.Max(1e-2, (1 - a) * _sigma[m] + a * Math.Sqrt(varr[m]));
                }
                _normFramesSeen += T;
                if (_autoFreezeNormFrames > 0 && _normFramesSeen >= _autoFreezeNormFrames) _normFrozen = true;
            }

            // z-norm frames
            var z = new double[T, M];
            for (int t = 0; t < T; t++)
                for (int m = 0; m < M; m++)
                    z[t, m] = (melLog[t, m] - _mu[m]) / _sigma[m];

            if (!_primedBooks) PrimeCodebooksZ(z);

            var tokens = new long[_nBooks, T];
            var frame = new float[M];
            var resid = new float[M];

            lock (_lock)
            {
                for (int t = 0; t < T; t++)
                {
                    for (int m = 0; m < M; m++) frame[m] = (float)z[t, m];

                    // book 0
                    int i0 = NearestCentroidB(0, frame);
                    tokens[0, t] = i0;
                    for (int m = 0; m < M; m++) resid[m] = frame[m] - _centroidsB[0, i0, m];

                    // book 1 on residual
                    int i1 = NearestCentroidB(1, resid);
                    tokens[1, t] = i1;

                    if (_isTraining)
                    {
                        UpdateCentroidB(0, i0, frame);
                        for (int m = 0; m < M; m++) resid[m] = frame[m] - _centroidsB[0, i0, m];
                        UpdateCentroidB(1, i1, resid);
                    }
                }
            }

            _framesSeen += T;
            if (_autoFreezeFrames > 0 && _framesSeen >= _autoFreezeFrames) _isTraining = false;

            return tokens;
        }

        public float[] Decode(long[,] tokens)
        {
            if (tokens == null || tokens.GetLength(1) == 0) return Array.Empty<float>();
            int T = tokens.GetLength(1), M = _melBands;

            // sum codebooks in z-space
            var z = new double[T, M];
            lock (_lock)
            {
                for (int t = 0; t < T; t++)
                {
                    int i0 = (int)tokens[0, t];
                    int i1 = tokens.GetLength(0) > 1 ? (int)tokens[1, t] : 0;
                    for (int m = 0; m < M; m++)
                    {
                        double v = _centroidsB[0, i0, m];
                        if (tokens.GetLength(0) > 1) v += _centroidsB[1, i1, m];
                        z[t, m] = v;
                    }
                }
            }

            // de-norm → log-mel power
            for (int t = 0; t < T; t++)
                for (int m = 0; m < M; m++)
                    z[t, m] = z[t, m] * _sigma[m] + _mu[m];

            ExpInPlace(z, 1e-8); // log->power mel
            var power = MelToLinearPowerPseudo(z, _melPinvB_M);
            var mag = SqrtElements(power);

            // >>> use Fast Griffin-Lim (more stable, less “static”) <<<
            var y = FastGriffinLim(mag, _nFft, _hop, _window, _griffinLimIters, 0.99, _rng, _fftTwiddles, _bitrev);

            // de-emphasis + peak normalize
            var yPre = y.Select(v => (float)v).ToArray();
            var yPost = DeEmphasis(yPre, 0.97f);
            float max = Math.Max(1e-6f, yPost.Select(MathF.Abs).Max());
            for (int i = 0; i < yPost.Length; i++) yPost[i] = Math.Clamp(yPost[i] / max, -1f, 1f);
            return yPost;
        }

        public float[] Debug_ReconstructFromInput_NoVQ(float[] mono24k)
        {
            if (mono24k == null || mono24k.Length == 0) return Array.Empty<float>();
            mono24k = PreEmphasis(mono24k, 0.97f);

            var mag = StftMagnitude(mono24k, _nFft, _hop, _window);
            var power = SquareElements(mag);
            var melLog = ApplyFilterbank(power, _melFB);
            LogInPlace(melLog, 1e-8);
            ExpInPlace(melLog, 1e-8);
            var powerLin = MelToLinearPowerPseudo(melLog, _melPinvB_M);
            var magLin = SqrtElements(powerLin);

            // use FGLA here too
            var y = FastGriffinLim(magLin, _nFft, _hop, _window, _griffinLimIters, 0.99, _rng, _fftTwiddles, _bitrev);

            var yPre = y.Select(v => (float)v).ToArray();
            var yPost = DeEmphasis(yPre, 0.97f);
            float max = Math.Max(1e-6f, yPost.Select(MathF.Abs).Max());
            for (int i = 0; i < yPost.Length; i++) yPost[i] = Math.Clamp(yPost[i] / max, -1f, 1f);
            return yPost;
        }

        public void Dispose() { }

        // ========== VQ helpers ==========

        private int NearestCentroidB(int book, ReadOnlySpan<float> x)
        {
            int best = 0; double bestD = double.MaxValue;
            for (int k = 0; k < _codebookSize; k++)
            {
                double d = 0;
                for (int m = 0; m < _melBands; m++)
                {
                    double df = x[m] - _centroidsB[book, k, m];
                    d += df * df;
                }
                if (d < bestD) { bestD = d; best = k; }
            }
            return best;
        }

        private void UpdateCentroidB(int book, int idx, ReadOnlySpan<float> x)
        {
            long cnt = ++_countsB[book, idx];
            for (int m = 0; m < _melBands; m++)
            {
                float c = _centroidsB[book, idx, m];
                c = c + (float)((x[m] - c) / Math.Max(1, (double)cnt));
                // clamp to a safe z range
                if (c < -4f) c = -4f; else if (c > 4f) c = 4f;
                _centroidsB[book, idx, m] = c;
            }
        }

        // k-means++ lite for book 0; prime book 1 on residuals
        private void PrimeCodebooksZ(double[,] zMel)
        {
            if (_primedBooks) return;
            int T = zMel.GetLength(0), M = zMel.GetLength(1);
            if (T == 0) return;

            float[] tmp = new float[M];

            // book 0
            var picks0 = new List<int>(); var dist2 = new double[T];
            Array.Fill(dist2, double.PositiveInfinity);
            picks0.Add(_rng.Next(0, T));
            for (int p = 1; p < Math.Min(_codebookSize, T); p++)
            {
                for (int t = 0; t < T; t++)
                {
                    double d = 0;
                    for (int m = 0; m < M; m++) { double df = zMel[t, m] - zMel[picks0[^1], m]; d += df * df; }
                    if (d < dist2[t]) dist2[t] = d;
                }
                double sum = dist2.Where(v => !double.IsInfinity(v)).Sum();
                if (!(sum > 0)) break;
                double r = _rng.NextDouble() * sum, acc = 0; int sel = 0;
                for (int t = 0; t < T; t++) { acc += dist2[t]; if (acc >= r) { sel = t; break; } }
                picks0.Add(sel);
            }
            for (int k = 0; k < Math.Min(_codebookSize, picks0.Count); k++)
                for (int m = 0; m < M; m++)
                    _centroidsB[0, k, m] = (float)zMel[picks0[k], m];

            // residuals after book 0
            var residual = new double[T, M];
            for (int t = 0; t < T; t++)
            {
                for (int m = 0; m < M; m++) tmp[m] = (float)zMel[t, m];
                int i0 = NearestCentroidB(0, tmp);
                for (int m = 0; m < M; m++)
                    residual[t, m] = zMel[t, m] - _centroidsB[0, i0, m];
            }

            // book 1 on residuals
            var picks1 = new List<int>(); Array.Fill(dist2, double.PositiveInfinity);
            picks1.Add(_rng.Next(0, T));
            for (int p = 1; p < Math.Min(_codebookSize, T); p++)
            {
                for (int t = 0; t < T; t++)
                {
                    double d = 0;
                    for (int m = 0; m < M; m++) { double df = residual[t, m] - residual[picks1[^1], m]; d += df * df; }
                    if (d < dist2[t]) dist2[t] = d;
                }
                double sum = dist2.Where(v => !double.IsInfinity(v)).Sum();
                if (!(sum > 0)) break;
                double r = _rng.NextDouble() * sum, acc = 0; int sel = 0;
                for (int t = 0; t < T; t++) { acc += dist2[t]; if (acc >= r) { sel = t; break; } }
                picks1.Add(sel);
            }
            for (int k = 0; k < Math.Min(_codebookSize, picks1.Count); k++)
                for (int m = 0; m < M; m++)
                    _centroidsB[1, k, m] = (float)residual[picks1[k], m];

            Array.Clear(_countsB, 0, _countsB.Length);
            _primedBooks = true;
        }

        // ========== DSP helpers ==========

        private static bool IsPowerOfTwo(int n) => (n & (n - 1)) == 0 && n > 0;

        private static double[] Hann(int n)
        {
            var w = new double[n];
            for (int i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.Cos(2 * Math.PI * i / (n - 1));
            return w;
        }

        private static (Complex[] tw, int[] br) PrecomputeFftTables(int n)
        {
            var tw = new Complex[n / 2];
            for (int k = 0; k < n / 2; k++)
            {
                double ang = -2 * Math.PI * k / n;
                tw[k] = new Complex(Math.Cos(ang), Math.Sin(ang));
            }
            var br = BitReverseTable(n);
            return (tw, br);
        }

        private static int[] BitReverseTable(int n)
        {
            int bits = (int)Math.Log2(n);
            var br = new int[n];
            for (int i = 0; i < n; i++)
            {
                int x = i, y = 0;
                for (int b = 0; b < bits; b++) { y = (y << 1) | (x & 1); x >>= 1; }
                br[i] = y;
            }
            return br;
        }

        private static void FFT(Complex[] a, Complex[] twiddles, int[] bitrev, bool inverse)
        {
            int n = a.Length;
            // bit-reversal
            for (int i = 0; i < n; i++)
            {
                int j = bitrev[i];
                if (j > i) (a[i], a[j]) = (a[j], a[i]);
            }
            for (int len = 2; len <= n; len <<= 1)
            {
                int half = len >> 1;
                int step = n / len;
                for (int i = 0; i < n; i += len)
                {
                    for (int j = 0; j < half; j++)
                    {
                        Complex w = inverse ? Complex.Conjugate(twiddles[j * step]) : twiddles[j * step];
                        Complex u = a[i + j];
                        Complex v = w * a[i + j + half];
                        a[i + j] = u + v;
                        a[i + j + half] = u - v;
                    }
                }
            }
            if (inverse)
            {
                double invN = 1.0 / n;
                for (int i = 0; i < n; i++) a[i] *= invN;
            }
        }

        private static double[,] StftMagnitude(float[] x, int nFft, int hop, double[] window)
        {
            int bins = nFft / 2 + 1;
            int T = Math.Max(1, (x.Length - nFft + hop) / hop);
            var mag = new double[T, bins];
            var frame = new Complex[nFft];
            var twBr = PrecomputeFftTables(nFft);

            for (int t = 0; t < T; t++)
            {
                int start = t * hop;
                for (int i = 0; i < nFft; i++)
                {
                    double s = 0;
                    int idx = start + i;
                    if (idx >= 0 && idx < x.Length) s = x[idx];
                    frame[i] = new Complex(s * window[i], 0);
                }
                FFT(frame, twBr.tw, twBr.br, inverse: false);
                for (int b = 0; b < bins; b++) mag[t, b] = frame[b].Magnitude;
            }
            return mag;
        }

        private static double[,] SquareElements(double[,] a)
        {
            int r = a.GetLength(0), c = a.GetLength(1);
            var o = new double[r, c];
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++) { double v = a[i, j]; o[i, j] = v * v; }
            return o;
        }

        private static double[,] SqrtElements(double[,] a)
        {
            int r = a.GetLength(0), c = a.GetLength(1);
            var o = new double[r, c];
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++) o[i, j] = Math.Sqrt(Math.Max(0, a[i, j]));
            return o;
        }

        private static void LogInPlace(double[,] a, double eps)
        {
            int r = a.GetLength(0), c = a.GetLength(1);
            for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) a[i, j] = Math.Log(eps + a[i, j]);
        }
        private static void ExpInPlace(double[,] a, double eps)
        {
            int r = a.GetLength(0), c = a.GetLength(1);
            for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) a[i, j] = Math.Max(0, Math.Exp(a[i, j]) - eps);
        }

        private static double[,] ApplyFilterbank(double[,] power, double[,] melFB)
        {
            int T = power.GetLength(0);
            int B = power.GetLength(1);
            int M = melFB.GetLength(0);
            var mel = new double[T, M];
            for (int t = 0; t < T; t++)
            {
                for (int m = 0; m < M; m++)
                {
                    double s = 0;
                    for (int b = 0; b < B; b++) s += power[t, b] * melFB[m, b];
                    mel[t, m] = s;
                }
            }
            return mel;
        }

        private static double[,] BuildMelFilterbank(double sr, int nFft, int bands, double fmin, double fmax)
        {
            int bins = nFft / 2 + 1;
            double hzToMel(double f) => 2595.0 * Math.Log10(1.0 + f / 700.0);
            double melToHz(double m) => 700.0 * (Math.Pow(10.0, m / 2595.0) - 1.0);

            fmin = Math.Max(1.0, fmin);
            fmax = Math.Min(fmax, sr / 2.0);

            double melMin = hzToMel(fmin);
            double melMax = hzToMel(fmax);
            var melEdges = new double[bands + 2];
            for (int i = 0; i < melEdges.Length; i++) melEdges[i] = melMin + (melMax - melMin) * i / (bands + 1);
            var hzEdges = melEdges.Select(m => melToHz(m)).ToArray();

            var freqs = new double[bins];
            for (int b = 0; b < bins; b++) freqs[b] = (sr / nFft) * b;

            var fb = new double[bands, bins];
            for (int m = 0; m < bands; m++)
            {
                double f0 = hzEdges[m], f1 = hzEdges[m + 1], f2 = hzEdges[m + 2];
                for (int b = 0; b < bins; b++)
                {
                    double f = freqs[b];
                    double w = 0;
                    if (f >= f0 && f <= f1) w = (f - f0) / Math.Max(1e-9, (f1 - f0));
                    else if (f > f1 && f <= f2) w = (f2 - f) / Math.Max(1e-9, (f2 - f1));
                    fb[m, b] = Math.Max(0, w);
                }
            }
            return fb;
        }

        private static double[,] BuildMelPseudoInverse(double[,] W, double lambda)
        {
            // W: [M, B] → P = (W^T W + λI)^-1 W^T  (B x M)
            int M = W.GetLength(0);
            int B = W.GetLength(1);

            var A = new double[B, B];
            for (int i = 0; i < B; i++)
                for (int j = 0; j < B; j++)
                {
                    double s = 0;
                    for (int m = 0; m < M; m++) s += W[m, i] * W[m, j];
                    A[i, j] = s + ((i == j) ? lambda : 0.0);
                }

            var Ainv = InvertMatrix(A);
            var WT = new double[B, M];
            for (int i = 0; i < B; i++)
                for (int m = 0; m < M; m++)
                    WT[i, m] = W[m, i];

            var P = new double[B, M];
            for (int i = 0; i < B; i++)
                for (int m = 0; m < M; m++)
                {
                    double s = 0;
                    for (int k = 0; k < B; k++) s += Ainv[i, k] * WT[k, m];
                    P[i, m] = s;
                }
            return P;
        }

        private static double[,] MelToLinearPowerPseudo(double[,] mel, double[,] pinvB_M)
        {
            // mel: [T, M], P: [B, M] -> power: [T, B]
            int T = mel.GetLength(0);
            int M = mel.GetLength(1);
            int B = pinvB_M.GetLength(0);
            var power = new double[T, B];
            for (int t = 0; t < T; t++)
                for (int b = 0; b < B; b++)
                {
                    double s = 0;
                    for (int m = 0; m < M; m++) s += mel[t, m] * pinvB_M[b, m];
                    power[t, b] = Math.Max(0.0, s);
                }
            return power;
        }

        private static double[,] InvertMatrix(double[,] A)
        {
            int n = A.GetLength(0);
            var a = new double[n, n];
            var inv = new double[n, n];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++) { a[i, j] = A[i, j]; inv[i, j] = (i == j) ? 1.0 : 0.0; }
            }
            for (int i = 0; i < n; i++)
            {
                int p = i; double best = Math.Abs(a[i, i]);
                for (int r = i + 1; r < n; r++)
                {
                    double v = Math.Abs(a[r, i]);
                    if (v > best) { best = v; p = r; }
                }
                if (best < 1e-15) throw new InvalidOperationException("Matrix near singular");
                if (p != i)
                {
                    for (int c = 0; c < n; c++) { (a[i, c], a[p, c]) = (a[p, c], a[i, c]); (inv[i, c], inv[p, c]) = (inv[p, c], inv[i, c]); }
                }
                double invDiag = 1.0 / a[i, i];
                for (int c = 0; c < n; c++) { a[i, c] *= invDiag; inv[i, c] *= invDiag; }
                for (int r = 0; r < n; r++)
                {
                    if (r == i) continue;
                    double f = a[r, i];
                    if (Math.Abs(f) < 1e-18) continue;
                    for (int c = 0; c < n; c++) { a[r, c] -= f * a[i, c]; inv[r, c] -= f * inv[i, c]; }
                }
            }
            return inv;
        }

        // Fast Griffin-Lim (with momentum)
        private static double[] FastGriffinLim(
            double[,] mag, int nFft, int hop, double[] window, int iters, double momentum,
            Random rng, Complex[] tw, int[] br)
        {
            int T = mag.GetLength(0);
            int bins = mag.GetLength(1);
            int len = (T - 1) * hop + nFft;

            var y = new double[len];
            var frame = new Complex[nFft];

            var Xprev = new Complex[T, bins];
            var Xcur = new Complex[T, bins];
            for (int t = 0; t < T; t++)
                for (int b = 0; b < bins; b++)
                {
                    double ph = rng.NextDouble() * 2 * Math.PI;
                    Xprev[t, b] = new Complex(mag[t, b] * Math.Cos(ph), mag[t, b] * Math.Sin(ph));
                    Xcur[t, b] = Xprev[t, b];
                }

            var wsum = new double[len];
            for (int t = 0; t < T; t++)
                for (int i = 0; i < nFft; i++)
                {
                    int idx = t * hop + i;
                    if (idx < len) wsum[idx] += window[i] * window[i];
                }

            for (int it = 0; it < iters; it++)
            {
                Array.Clear(y, 0, y.Length);
                for (int t = 0; t < T; t++)
                {
                    for (int b = 0; b < bins; b++) frame[b] = Xcur[t, b];
                    for (int b = bins; b < nFft; b++) frame[b] = Complex.Zero;
                    for (int b = 1; b < bins - 1; b++) frame[nFft - b] = Complex.Conjugate(frame[b]);

                    FFT(frame, tw, br, inverse: true);

                    int start = t * hop;
                    for (int i = 0; i < nFft; i++)
                    {
                        int idx = start + i; if (idx >= len) break;
                        y[idx] += frame[i].Real * window[i];
                    }
                }

                var Xnew = new Complex[T, bins];
                for (int t = 0; t < T; t++)
                {
                    int start = t * hop;
                    for (int i = 0; i < nFft; i++)
                    {
                        double s = 0;
                        int idx = start + i;
                        if (idx >= 0 && idx < len) s = y[idx] * window[i];
                        frame[i] = new Complex(s, 0);
                    }
                    FFT(frame, tw, br, inverse: false);

                    for (int b = 0; b < bins; b++)
                    {
                        var S = frame[b];
                        double a = S.Magnitude;
                        if (a < 1e-12) { Xnew[t, b] = Xcur[t, b]; continue; }
                        var unit = S / a;
                        var proj = unit * mag[t, b];
                        var mom = proj + (proj - Xprev[t, b]) * momentum;
                        Xprev[t, b] = Xcur[t, b];
                        Xcur[t, b] = mom;
                    }
                }
            }

            Array.Clear(y, 0, y.Length);
            for (int t = 0; t < T; t++)
            {
                for (int b = 0; b < bins; b++) frame[b] = Xcur[t, b];
                for (int b = bins; b < nFft; b++) frame[b] = Complex.Zero;
                for (int b = 1; b < bins - 1; b++) frame[nFft - b] = Complex.Conjugate(frame[b]);

                FFT(frame, tw, br, inverse: true);

                int start = t * hop;
                for (int i = 0; i < nFft; i++)
                {
                    int idx = start + i; if (idx >= y.Length) break;
                    y[idx] += frame[i].Real * window[i];
                }
            }

            for (int i = 0; i < y.Length; i++) if (wsum[i] > 1e-12) y[i] /= wsum[i];
            return y;
        }

        private static float[] PreEmphasis(float[] x, float a = 0.97f)
        {
            if (x == null || x.Length == 0) return Array.Empty<float>();
            var y = new float[x.Length];
            y[0] = x[0];
            for (int i = 1; i < x.Length; i++) y[i] = x[i] - a * x[i - 1];
            return y;
        }

        private static float[] DeEmphasis(float[] x, float a = 0.97f)
        {
            if (x == null || x.Length == 0) return Array.Empty<float>();
            var y = new float[x.Length];
            y[0] = x[0];
            for (int i = 1; i < x.Length; i++) y[i] = x[i] + a * y[i - 1];
            return y;
        }
    }

    public sealed class UtteranceState
    {
        public ConcurrentQueue<byte[]> Chunks { get; } = new();
        public string Format { get; set; } = "pcm16-16k";
        public long LastReceiveMs { get; set; }
        public volatile bool Done; // VAD end or timeout
    }
}
