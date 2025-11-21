
using MACKDEV.AI.Persistence;
using System.Drawing;
using System.Drawing.Imaging;
using System.Text.Json;

namespace MACKDEV.AI
{
    // Minimal, dependency-free “appearance sketch” from ROIs:
    // - If no ROIs provided, uses full-frame.
    // - For each frame×ROI: grayscale ? downsample to 16×8 ? accumulate/average.
    // - Flatten 16×8=128 to embedding.
    public sealed class BasicVideoFeatureExtractor : IVideoFeatureExtractor
    {
        public VideoFeatures Extract(IReadOnlyList<VideoFrame> frames, IReadOnlyList<ROI> rois)
        {
            if (frames == null || frames.Count == 0) throw new ArgumentException("No frames.");
            int fw = frames[0].Width, fh = frames[0].Height;

            var usedRois = (rois != null && rois.Count > 0)
                ? rois
                : new[] { new ROI(0, 0, fw, fh) };

            // Accumulate 128-D embedding over frames × rois
            var acc = new double[128];
            int n = 0;

            foreach (var f in frames)
            {
                using var ms = new MemoryStream(f.Jpeg, writable: false);
                using var bmp = new Bitmap(ms);
                int w = bmp.Width, h = bmp.Height;

                // Precompute grayscale for this frame once
                var gray = new float[w * h];
                for (int y = 0; y < h; y++)
                {
                    for (int x = 0; x < w; x++)
                    {
                        var c = bmp.GetPixel(x, y);
                        gray[y * w + x] = (0.299f * c.R + 0.587f * c.G + 0.114f * c.B) / 255f;
                    }
                }

                foreach (var r0 in usedRois)
                {
                    var r = ClampRoi(r0, w, h);
                    var feat128 = Pool128(gray, w, h, r);
                    for (int i = 0; i < 128; i++) acc[i] += feat128[i];
                    n++;
                }
            }

            // Average + L2 normalize
            var out128 = new float[128];
            if (n > 0)
            {
                double nrm = 1e-9;
                for (int i = 0; i < 128; i++) { out128[i] = (float)(acc[i] / n); nrm += out128[i] * out128[i]; }
                nrm = Math.Sqrt(nrm);
                for (int i = 0; i < 128; i++) out128[i] = (float)(out128[i] / nrm);
            }

            return new VideoFeatures
            {
                Embedding128 = out128,
                UsedRois = usedRois,
                FrameWidth = fw,
                FrameHeight = fh
            };
        }

        private static ROI ClampRoi(ROI r, int fw, int fh)
        {
            int x = Math.Clamp(r.X, 0, fw - 1);
            int y = Math.Clamp(r.Y, 0, fh - 1);
            int w = Math.Clamp(r.Width, 1, fw - x);
            int h = Math.Clamp(r.Height, 1, fh - y);
            return new ROI(x, y, w, h);
        }

        // 8x8 grid mean/std over ROI -> 128 dims
        private static float[] Pool128(float[] gray, int w, int h, ROI roi)
        {
            const int gx = 8, gy = 8;
            var feat = new float[128];
            int k = 0;
            int xR = roi.X, yR = roi.Y, wR = roi.Width, hR = roi.Height;

            for (int cy = 0; cy < gy; cy++)
            {
                for (int cx = 0; cx < gx; cx++)
                {
                    int x0 = xR + (cx * wR) / gx, x1 = xR + ((cx + 1) * wR) / gx;
                    int y0 = yR + (cy * hR) / gy, y1 = yR + ((cy + 1) * hR) / gy;
                    x0 = Math.Clamp(x0, 0, w - 1); x1 = Math.Clamp(x1, 0, w);
                    y0 = Math.Clamp(y0, 0, h - 1); y1 = Math.Clamp(y1, 0, h);

                    double sum = 0, sum2 = 0; int cnt = 0;
                    for (int yy = y0; yy < y1; yy++)
                    {
                        int row = yy * w;
                        for (int xx = x0; xx < x1; xx++)
                        {
                            float g = gray[row + xx];
                            sum += g; sum2 += g * g; cnt++;
                        }
                    }

                    float mean = cnt > 0 ? (float)(sum / cnt) : 0f;
                    float var = cnt > 0 ? (float)(sum2 / cnt - mean * mean) : 0f;
                    feat[k++] = mean;
                    feat[k++] = MathF.Sqrt(MathF.Max(0f, var));
                }
            }
            return feat;
        }
    }
    public readonly record struct ROI(int X, int Y, int Width, int Height);

    public sealed class VideoFeatures
    {
        public float[] Embedding128 { get; init; } = System.Array.Empty<float>();
        public IReadOnlyList<ROI> UsedRois { get; init; } = System.Array.Empty<ROI>();
        public int FrameWidth { get; init; }
        public int FrameHeight { get; init; }
    }

    public interface IVideoFeatureExtractor
    {
        // Input: frames/ROIs for a window; Output: 128-D embedding + ROIs actually used
        VideoFeatures Extract(System.Collections.Generic.IReadOnlyList<MACKDEV.VideoFrame> frames,
                              System.Collections.Generic.IReadOnlyList<ROI> rois);
    }
    public interface IVideoEmbedder
    {
        // Parent/clip-level vector (e.g., pooled keyframes) if desired; can be stubbed for now
        ValueTask<float[]> EmbedKeyframeAsync(ReadOnlyMemory<byte> jpeg, int width, int height, CancellationToken ct = default);
    }
    public interface IImageEmbedder
    {
        ValueTask<float[]> EmbedJpegAsync(ReadOnlyMemory<byte> jpeg, int width, int height, CancellationToken ct = default);
    }
    public partial class VisionPatch
    {
        public long TsMs { get; init; }
        public int Width { get; init; }
        public int Height { get; init; }
        public byte[] Jpeg { get; init; } = Array.Empty<byte>();
        public float[] Embed { get; init; } = Array.Empty<float>();

        public static async Task SaveRoiImageMemoriesAsync(
            InMemoryGraph graph, IMemoryStore mem, IImageEmbedder emb, IOcr ocr, IRoiHashWriter hashWriter,
            byte[] jpeg, long tsMs, CancellationToken ct)
        {
            using var bmp = JpegToBitmap(jpeg, out int w, out int h);
            var rects = RoiPicker.Detect(bmp, tsMs);
            if (rects.Count == 0) return;
            foreach (var r in rects)
            {
                 var crop = CropJpeg(bmp, r); // returns ROI jpeg bytes
                var v = await emb.EmbedJpegAsync(crop, r.Width, r.Height, ct);

                // Include a short hash suffix to avoid ID collisions across re-scans
                var ah = RoiPicker.Ahash64(crop.Span);
                string id = $"img:{tsMs}:{r.X}:{r.Y}:{r.Width}x{r.Height}:{(ah & 0xFFFF):x4}";
                await mem.BumpUsageAsync(new[] { id }, tsMs, retentionBoost: 0.02f, pinIfPopular: true);
                // Bind & persist the aHash (memId -> hash)
                RoiPicker.BindMemory(id, ah);
                                try { await hashWriter.UpsertAsync(id, ah, tsMs, ct); } catch { /* best-effort */ }
                // Persist as AIMemory rows: image + optional OCR child
                var (imgId, txtId) = await TrySaveImageTextMemory(mem, id, crop.ToArray(), v, tsMs, ocr, r.Width, r.Height, ct);
                if (!string.IsNullOrEmpty(txtId)) RoiPicker.Feedback(ah, 0.6f, tsMs);
            }
        }
        // === Bitmap/JPEG helpers ===
        private static Bitmap JpegToBitmap(byte[] jpeg, out int w, out int h)
        {
            var ms = new MemoryStream(jpeg, writable: false);
            var bmp = new Bitmap(ms); // System.Drawing decodes here
            w = bmp.Width; h = bmp.Height;
            return bmp;
        }
        private static ReadOnlyMemory<byte> CropJpeg(Bitmap src, Rectangle r, long quality = 75L)
        {
            var rr = Rectangle.Intersect(new Rectangle(0, 0, src.Width, src.Height), r);
            using var crop = src.Clone(rr, src.PixelFormat);
            using var ms = new MemoryStream();
            var enc = ImageCodecInfo.GetImageEncoders().FirstOrDefault(e => e.MimeType == "image/jpeg");
            var ep = new EncoderParameters(1);
            ep.Param[0] = new EncoderParameter(System.Drawing.Imaging.Encoder.Quality, quality);
            crop.Save(ms, enc, ep);
            return new ReadOnlyMemory<byte>(ms.ToArray());
        }
    }

    public static class VisionEmbed
    {
        /// <summary>
        /// Returns a 64-dim embedding by downsampling to 8x8 grayscale.
        /// </summary>
        public static float[] Compute(byte[] jpeg, out int w, out int h)
        {
            using var ms = new MemoryStream(jpeg);
            using var bmp = new Bitmap(ms);
            w = bmp.Width; h = bmp.Height;
            int tw = 8, th = 8;
            var v = new float[tw * th];
            for (int y = 0; y < th; y++)
            {
                for (int x = 0; x < tw; x++)
                {
                    // nearest-neighbor sample
                    int sx = (int)Math.Min(w - 1, Math.Round((x + 0.5) * w / tw));
                    int sy = (int)Math.Min(h - 1, Math.Round((y + 0.5) * h / th));
                    var c = bmp.GetPixel(Math.Max(0, sx), Math.Max(0, sy));
                    var g = (0.299 * c.R + 0.587 * c.G + 0.114 * c.B) / 255.0;
                    v[y * tw + x] = (float)g;
                }
            }
            // zero-mean, unit length
            float mean = 0f;
            for (int i = 0; i < v.Length; i++) mean += v[i];
            mean /= v.Length;
            double norm = 1e-9;
            for (int i = 0; i < v.Length; i++) { v[i] -= mean; norm += v[i] * v[i]; }
            var s = (float)Math.Sqrt(norm);
            for (int i = 0; i < v.Length; i++) v[i] /= s;
            return v;
        }
    }

    /// <summary>
    /// Smart ROI picker: motion + edges + novelty + simple template memory with rewardable adjustments.
    /// No external deps; persists state in-memory (process lifetime). Future: expose a persistence hook if needed.
    /// </summary>
    public static class RoiPicker
    {
        // Tunables
        private const int MaxRoisPerFrame = 6;
        private const int MinRoiSize = 48;     // px
        private const int MaxRoiSize = 256;    // px
        private const float MotionWeight = 0.6f;
        private const float EdgeWeight = 0.4f;
        private const float BaseThreshold = 0.12f; // saliency threshold (0..1)
        private const int NmsIouPerc = 55;     // 55% IoU suppression
        private const int MinMsBetweenSimilar = 1500;

        // State (process lifetime)
        private static float[]? _prevGray;
        private static int _pw, _ph;
        private static readonly List<(Rectangle rect, long ts)> _recent = new();
        private static readonly Dictionary<ulong, (float weight, long lastTs)> _templates = new(); // aHash -> weight
        private static readonly Dictionary<string, ulong> _memToHash = new(); // memory id -> aHash
        private static readonly object _lock = new();
        private static bool _loaded = false;
        private static long _lastSave = 0;
        private static string StatePath => Path.Combine(GetAppData(), "roi_state.json");
        private static string GetAppData()
        {
            var root = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
            var dir = Path.Combine(root, "MACKDEV_AI");
            if (!Directory.Exists(dir)) Directory.CreateDirectory(dir);
            return dir;
        }

        public static List<Rectangle> Detect(Bitmap bmp, long tsMs)
        {
            int w = bmp.Width, h = bmp.Height;
            var gray = ToGray(bmp);
            var edge = Sobel(gray, w, h);
            var motion = Motion(gray, w, h, tsMs);

            // Saliency = weighted normalized maps
            Normalize(edge);
            Normalize(motion);
            var sal = new float[gray.Length];
            for (int i = 0; i < sal.Length; i++)
                sal[i] = MotionWeight * motion[i] + EdgeWeight * edge[i];

            // Propose multi-scale windows
            var cands = ProposeWindows(w, h, new[] { 0.18f, 0.26f, 0.36f }); // relative sizes
            var scored = new List<(Rectangle r, float s)>(cands.Count);
            foreach (var r in cands)
            {
                var s = Mean(sal, w, r);
                if (s < BaseThreshold) continue;
                // Template weight boost (if seen/valuable before)
                var estHash = EstLocalHash(gray, w, r);
                if (_templates.TryGetValue(estHash, out var tw))
                {
                    var ageBoost = Math.Clamp(1f - (tsMs - tw.lastTs) / 30000f, 0f, 1f); // decay 30s
                    s += 0.05f * tw.weight + 0.05f * ageBoost;
                }
                scored.Add((r, s));
            }

            // Sort, NMS, throttle duplicates
            scored.Sort((a, b) => b.s.CompareTo(a.s));
            var picked = new List<Rectangle>(MaxRoisPerFrame);
            foreach (var (r, _) in scored)
            {
                if (picked.Count >= MaxRoisPerFrame) break;
                if (TooSmall(r) || TooLarge(r, w, h)) continue;
                if (picked.Any(p => IoU(p, r) > NmsIouPerc)) continue;
                if (_recent.Any(p => IoU(p.rect, r) > NmsIouPerc && tsMs - p.ts < MinMsBetweenSimilar)) continue;
                picked.Add(r);
            }
            // Bookkeep
            _recent.RemoveAll(x => tsMs - x.ts > 4000);
            _recent.AddRange(picked.Select(r => (r, tsMs)));
            TrySaveState(tsMs);
            return picked;
        }

        public static void RecordSelection(ulong ahash, long tsMs)
        {
             lock (_lock)
            {
                if (_templates.TryGetValue(ahash, out var t))
                    _templates[ahash] = (MathF.Min(1.5f, t.weight + 0.02f), tsMs);
                else
                    _templates[ahash] = (0.05f, tsMs);
            }
        }
        public static void Feedback(ulong ahash, float reward, long tsMs) // call later if ROI proved valuable
        {
            lock (_lock)
            {
                if (!_templates.TryGetValue(ahash, out var t)) t = (0f, tsMs);
                var w = Math.Clamp(t.weight + 0.2f * reward, 0f, 2f);
                _templates[ahash] = (w, tsMs);
            }
            TrySaveState(tsMs);
        }
        public static void BindMemory(string memId, ulong ahash) => _memToHash[memId] = ahash;
        public static void FeedbackForMemory(string memId, float reward, long tsMs)
        {
            if (_memToHash.TryGetValue(memId, out var ah)) Feedback(ah, reward, tsMs);
        }
         private static void EnsureLoaded()
        {
            if (_loaded) return;
            lock (_lock)
            {
                if (_loaded) return;
                try
                {
                    if (File.Exists(StatePath))
                    {
                        var json = File.ReadAllText(StatePath);
                        var s = JsonSerializer.Deserialize<StateDto>(json);
                        if (s != null)
                        {
                            _templates.Clear();
                           foreach (var kv in s.Templates) _templates[kv.Key] = (kv.Value.Weight, kv.Value.LastTs);
                            _memToHash.Clear();
                            foreach (var kv in s.MemToHash) _memToHash[kv.Key] = kv.Value;
                        }
                    }
                }
                catch { /* ignore */ }
                _loaded = true;
            }
        }
        private static void TrySaveState(long nowMs)
        {
            if (nowMs - _lastSave < 1500) return;
            _lastSave = nowMs;
            try
            {
                var dto = new StateDto
                {
                    Templates = _templates.ToDictionary(k => k.Key, v => new TemplateDto { Weight = v.Value.weight, LastTs = v.Value.lastTs }),
                    MemToHash = new Dictionary<string, ulong>(_memToHash)
                };
                var json = JsonSerializer.Serialize(dto, new JsonSerializerOptions { WriteIndented = false });
                File.WriteAllText(StatePath, json);
            }
            catch { /* ignore */ }
        }
        private sealed class StateDto
        {
            public Dictionary<ulong, TemplateDto> Templates { get; set; } = new();
            public Dictionary<string, ulong> MemToHash { get; set; } = new();
        }
        private sealed class TemplateDto { public float Weight { get; set; } public long LastTs { get; set; } }

    public static ulong Ahash64(ReadOnlySpan<byte> jpeg)
        {
            using var ms = new MemoryStream(jpeg.ToArray(), writable: false);
            using var bmp = new Bitmap(ms);
            return Ahash64(bmp);
        }

        // ======== low-level helpers ========
        private static float[] ToGray(Bitmap bmp)
        {
            int w = bmp.Width, h = bmp.Height;
            var g = new float[w * h];
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++)
                {
                    var c = bmp.GetPixel(x, y);
                    g[y * w + x] = (0.299f * c.R + 0.587f * c.G + 0.114f * c.B) / 255f;
                }
            }
            return g;
        }
        private static float[] Sobel(float[] g, int w, int h)
        {
            var o = new float[g.Length];
            for (int y = 1; y < h - 1; y++)
            {
                int yw = y * w;
                for (int x = 1; x < w - 1; x++)
                {
                    float gx = (-1 * g[yw - w + x - 1]) + (1 * g[yw - w + x + 1])
                             + (-2 * g[yw + x - 1])     + (2 * g[yw + x + 1])
                             + (-1 * g[yw + w + x - 1]) + (1 * g[yw + w + x + 1]);
                    float gy = ( 1 * g[yw - w + x - 1]) + (2 * g[yw - w + x]) + (1 * g[yw - w + x + 1])
                             + (-1 * g[yw + w + x - 1]) + (-2 * g[yw + w + x]) + (-1 * g[yw + w + x + 1]);
                    o[yw + x] = MathF.Sqrt(gx * gx + gy * gy);
                }
            }
            return o;
        }
        private static float[] Motion(float[] g, int w, int h, long tsMs)
        {
            var m = new float[g.Length];
            if (_prevGray == null || _pw != w || _ph != h)
            {
                _prevGray = (float[])g.Clone(); _pw = w; _ph = h;
                return m;
            }
            for (int i = 0; i < g.Length; i++)
                m[i] = MathF.Abs(g[i] - _prevGray[i]);
            // EMA background update
            for (int i = 0; i < g.Length; i++)
                _prevGray[i] = 0.90f * _prevGray[i] + 0.10f * g[i];
            return m;
        }
        private static void Normalize(float[] a)
        {
            float max = 0f; for (int i = 0; i < a.Length; i++) if (a[i] > max) max = a[i];
            if (max <= 1e-6f) return;
            float inv = 1f / max; for (int i = 0; i < a.Length; i++) a[i] *= inv;
        }
        private static bool TooSmall(Rectangle r) => r.Width < MinRoiSize || r.Height < MinRoiSize;
        private static bool TooLarge(Rectangle r, int w, int h) => r.Width > Math.Min(MaxRoiSize, w) || r.Height > Math.Min(MaxRoiSize, h);
        private static int IoU(Rectangle a, Rectangle b)
        {
            var inter = Rectangle.Intersect(a, b);
            if (inter.Width <= 0 || inter.Height <= 0) return 0;
            int interA = inter.Width * inter.Height;
            int unionA = a.Width * a.Height + b.Width * b.Height - interA;
            return (int)Math.Round(100.0 * interA / Math.Max(1, unionA));
        }
        private static float Mean(float[] map, int w, Rectangle r)
        {
            int x0 = Math.Clamp(r.X, 0, w - 1);
            int x1 = Math.Clamp(r.Right - 1, 0, w - 1);
            int y0 = Math.Clamp(r.Y, 0, (map.Length / w) - 1);
            int y1 = Math.Clamp(r.Bottom - 1, 0, (map.Length / w) - 1);
            double s = 0; int c = 0;
            for (int y = y0; y <= y1; y++)
                for (int x = x0; x <= x1; x++) { s += map[y * w + x]; c++; }
            return c == 0 ? 0f : (float)(s / c);
        }
        private static List<Rectangle> ProposeWindows(int w, int h, float[] relSizes)
        {
            var list = new List<Rectangle>();
            foreach (var rs in relSizes)
            {
                int rw = Math.Max(MinRoiSize, (int)(w * rs));
                int rh = Math.Max(MinRoiSize, (int)(h * rs));
                int strideX = Math.Max(rw / 2, MinRoiSize / 2);
                int strideY = Math.Max(rh / 2, MinRoiSize / 2);
                for (int y = 0; y + rh <= h; y += strideY)
                    for (int x = 0; x + rw <= w; x += strideX)
                        list.Add(new Rectangle(x, y, rw, rh));
            }
            return list;
        }
        private static ulong EstLocalHash(float[] gray, int w, Rectangle r)
        {
            // Coarse aHash estimate without re-encoding: sample 8x8 grid from gray
            int gw = 8, gh = 8;
            var vals = new float[gw * gh];
            for (int yy = 0; yy < gh; yy++)
            {
                int sy = r.Y + (yy * r.Height) / gh;
                for (int xx = 0; xx < gw; xx++)
                {
                    int sx = r.X + (xx * r.Width) / gw;
                    vals[yy * gw + xx] = gray[Math.Clamp(sy, 0, gray.Length / w - 1) * w + Math.Clamp(sx, 0, w - 1)];
                }
            }
            float mean = vals.Average();
            ulong hash = 0UL;
            for (int i = 0; i < vals.Length; i++)
                if (vals[i] >= mean) hash |= (1UL << i);
            return hash;
        }
        private static ulong Ahash64(Bitmap bmp)
        {
            using var small = new Bitmap(8, 8);
            using (var g = Graphics.FromImage(small)) { g.DrawImage(bmp, 0, 0, 8, 8); }
            float sum = 0f;
            var v = new float[64];
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++)
                {
                    var c = small.GetPixel(x, y);
                    var gr = (0.299f * c.R + 0.587f * c.G + 0.114f * c.B) / 255f;
                    v[y * 8 + x] = gr; sum += gr;
                }
            float mean = sum / 64f;
            ulong hash = 0UL;
            for (int i = 0; i < 64; i++) if (v[i] >= mean) hash |= (1UL << i);
            return hash;
        }
    }
}




namespace MACKDEV.AI
{
    using System;
    using System.Drawing;

    public static class VisionEmbedV2
    {
        // Base 8×8 gray (64) + 8 orientation bins (HOG?lite) = 72?D
        public static float[] Compute(byte[] jpeg, out int w, out int h, out Rectangle roi)
        {
            using var ms = new MemoryStream(jpeg);
            using var bmp = new Bitmap(ms);
            w = bmp.Width; h = bmp.Height;


            // 1) Gradient magnitude + orientation
            var mag = new double[w * h]; var ang = new double[w * h];
            for (int y = 1; y < h - 1; y++)
                for (int x = 1; x < w - 1; x++)
                {
                    var c00 = bmp.GetPixel(x - 1, y); var c10 = bmp.GetPixel(x + 1, y);
                    var c01 = bmp.GetPixel(x, y - 1); var c11 = bmp.GetPixel(x, y + 1);
                    double gL = 0.299 * c00.R + 0.587 * c00.G + 0.114 * c00.B;
                    double gR = 0.299 * c10.R + 0.587 * c10.G + 0.114 * c10.B;
                    double gU = 0.299 * c01.R + 0.587 * c01.G + 0.114 * c01.B;
                    double gD = 0.299 * c11.R + 0.587 * c11.G + 0.114 * c11.B;
                    double gx = gR - gL, gy = gD - gU;
                    int idx = y * w + x; mag[idx] = Math.Sqrt(gx * gx + gy * gy); ang[idx] = Math.Atan2(gy, gx); // ??..?
                }


            // 2) Largest salient ROI by simple sliding window (quarter size)
            int rw = Math.Max(16, w / 4), rh = Math.Max(16, h / 4);
            int bx = 0, by = 0; double best = -1;
            for (int y = 0; y + rh <= h; y += Math.Max(4, rh / 8))
                for (int x = 0; x + rw <= w; x += Math.Max(4, rw / 8))
                {
                    double s = 0; for (int yy = y; yy < y + rh; yy++)
                        for (int xx = x; xx < x + rw; xx++) s += mag[yy * w + xx];
                    if (s > best) { best = s; bx = x; by = y; }
                }
            roi = new Rectangle(bx, by, rw, rh);

            // After ROI is chosen
            using var ms2 = new MemoryStream(jpeg);
            using var bmp2 = new Bitmap(ms2);
            var crop = new Rectangle(bx, by, rw, rh);
            using var roiBmp = bmp2.Clone(crop, bmp2.PixelFormat);

            // Downsample ROI ? 8x8 gray, normalized
            var gray64 = new float[64];
            {
                int tw = 8, th = 8;
                for (int y = 0; y < th; y++)
                    for (int x = 0; x < tw; x++)
                    {
                        int sx = Math.Min(roiBmp.Width - 1, (int)Math.Round((x + 0.5) * roiBmp.Width / tw));
                        int sy = Math.Min(roiBmp.Height - 1, (int)Math.Round((y + 0.5) * roiBmp.Height / th));
                        var c = roiBmp.GetPixel(Math.Max(0, sx), Math.Max(0, sy));
                        var g = (0.299 * c.R + 0.587 * c.G + 0.114 * c.B) / 255.0;
                        gray64[y * tw + x] = (float)g;
                    }
                // zero-mean, unit-length
                float mean = gray64.Sum() / 64f;
                double norm = 1e-9;
                for (int i = 0; i < 64; i++) { gray64[i] -= mean; norm += gray64[i] * gray64[i]; }
                var s = (float)Math.Sqrt(norm);
                for (int i = 0; i < 64; i++) gray64[i] /= s;
            }
            // 3) Base 8×8 grayscale embedding from ROI center crop
          //  var gray64 = VisionEmbed.Compute(jpeg, out _, out _); // reuse & normalize


            // 4) 8?bin orientation histogram within ROI
            var bins = new double[8];
            for (int y = roi.Top; y < roi.Bottom; y++)
                for (int x = roi.Left; x < roi.Right; x++)
                {
                    int idx = y * w + x;
                    double a = (ang[idx] + Math.PI) / (2 * Math.PI); // 0..1
                    int b = Math.Clamp((int)Math.Floor(8 * a), 0, 7);
                    bins[b] += mag[idx];
                }
            // L2 ? float
            double binsNorm = Math.Sqrt(bins.Sum(v => v * v)) + 1e-9;
            var h8 = bins.Select(v => (float)(v / binsNorm)).ToArray();


            var out72 = new float[72];
            Array.Copy(gray64, 0, out72, 0, 64);
            Array.Copy(h8, 0, out72, 64, 8);
            return out72;
        }
    }
     // ==== Minimal image embedder (wraps VisionEmbed.Compute) ====
    public sealed class SimpleImageEmbedder : IImageEmbedder
    {
        public ValueTask<float[]> EmbedJpegAsync(ReadOnlyMemory<byte> jpeg, int width, int height, CancellationToken ct = default)
        {
            int w, h;
            var v = VisionEmbed.Compute(jpeg.ToArray(), out w, out h);
            return ValueTask.FromResult(v);
        }
    }

    // ===== store-as-memory helper (reflection; compile-safe across schema variants) =====
    public partial class VisionPatch
    {
        public static async Task<(string imgId, string? txtId)> TrySaveImageTextMemory(
            IMemoryStore mem, string baseId, byte[] cropBytes, float[] embed, long tsMs, IOcr ocr, int w, int h, CancellationToken ct)
        {
            string imgId = baseId; string? txtId = null;
            // Reflect AIMemory type
            var aimType = AppDomain.CurrentDomain.GetAssemblies()
                .SelectMany(a => { try { return a.GetTypes(); } catch { return Array.Empty<Type>(); } })
                .FirstOrDefault(t => t.Name == "AIMemory");
            if (aimType == null) { await mem.BumpUsageAsync(new[] { imgId }, tsMs); return (imgId, null); }

            object MakeMem(string id, string modality, string? parentId, string? blobKind, byte[]? blob, float[]? emb, string? text)
            {
                var o = Activator.CreateInstance(aimType)!;
                void Set(string name, object? value)
                {
                    var p = aimType.GetProperty(name); if (p != null && p.CanWrite && value != null) p.SetValue(o, value);
                }
                Set("Id", id);
                Set("Modality", EnumOrString(aimType, "Modality", modality));
                Set("ParentId", parentId);
                Set("BlobKind", blobKind);
                Set("Blob", blob);
                Set("Embed", emb);
                Set("Text", text);
                Set("FirstMs", tsMs);
                Set("LastUseMs", tsMs);
                Set("Uses", 1);
                return o;
            }
            object EnumOrString(Type aimType, string prop, string value)
            {
                var p = aimType.GetProperty(prop);
                if (p == null) return value;
                var pt = Nullable.GetUnderlyingType(p.PropertyType) ?? p.PropertyType;
                if (pt.IsEnum)
                {
                    foreach (var v in Enum.GetValues(pt))
                        if (string.Equals(v.ToString(), value, StringComparison.OrdinalIgnoreCase)) return v;
                }
                return value;
            }
            // Save image memory
            var imgMem = MakeMem(imgId, "Image", null, "image/jpeg", cropBytes, embed, null);
            await InvokeSaveAsync(mem, imgMem, ct);
            // OCR child
            var text = await ocr.RecognizeAsync(cropBytes, w, h, ct);
            if (!string.IsNullOrWhiteSpace(text))
            {
                txtId = $"txt:{imgId}";
                var txtMem = MakeMem(txtId, "Text", imgId, "text/plain", null, null, text);
                await InvokeSaveAsync(mem, txtMem, ct);
            }
            return (imgId, txtId);
        }
        private static async Task InvokeSaveAsync(IMemoryStore mem, object memObj, CancellationToken ct)
        {
            var mi = mem.GetType().GetMethod("SaveAsync", new[] { memObj.GetType(), typeof(CancellationToken) })
                  ?? mem.GetType().GetMethod("SaveAsync"); // looser match fallback
            if (mi == null)
            {
                // fallback: at least bump usage to mark existence
                var idProp = memObj.GetType().GetProperty("Id");
                if (idProp?.GetValue(memObj) is string id) await mem.BumpUsageAsync(new[] { id }, DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
                return;
            }
            var result = mi.Invoke(mem, mi.GetParameters().Length == 2 ? new object[] { memObj, ct } : new object[] { memObj });
            if (result is Task t) await t;
        }
    }
}
