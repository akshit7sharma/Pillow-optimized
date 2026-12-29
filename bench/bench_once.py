"""One benchmark round for one Pillow build, in a fresh process.

Times each workload (median of 5 calls after a warm-up) and hashes its
output, so builds can be compared for speed and for identical bytes.
Prints one JSON object.
"""
import hashlib, io, json, random, statistics, sys, time

from PIL import Image, ImageEnhance, ImageFilter

R = Image.Resampling
hopper = sys.argv[1]


def _photo(w=1920, h=1080):
    base = Image.open(hopper).convert("RGB")
    im = base.resize((w, h), R.BICUBIC)
    rnd = random.Random(1)
    noise = Image.frombytes("RGB", (w, h), rnd.randbytes(w * h * 3))
    return Image.blend(im, noise, 0.15)


_RGB = _photo()
_RGBA = _RGB.copy()
_RGBA.putalpha(_RGB.convert("L"))
_L = _RGB.convert("L")
_RGB_HALF = _RGB.resize((960, 540))
_K5 = ImageFilter.Kernel((5, 5), [1, 2, 3, 2, 1, 2, 4, 6, 4, 2, 3, 6, -60, 6, 3,
                                  2, 4, 6, 4, 2, 1, 2, 3, 2, 1], scale=1, offset=128)
_GRAPHIC = Image.new("RGB", (1920, 1080), (20, 30, 40))
for _i in range(60):
    _GRAPHIC.paste((_i * 4 % 256, 90, 200), (_i * 30, _i * 15, _i * 30 + 200, _i * 15 + 100))
_AFF = (0.92, 0.12, 40.0, -0.08, 0.95, 30.0)


def png(im, **kw):
    b = io.BytesIO()
    im.save(b, "PNG", **kw)
    return b.getvalue()


WORKLOADS = {
    "convert_rgb_hsv": lambda: _RGB.convert("HSV"),
    "convert_rgba_hsv": lambda: _RGBA.convert("HSV"),
    "filter_sharpen_rgb": lambda: _RGB.filter(ImageFilter.SHARPEN),
    "filter_smooth_l": lambda: _L.filter(ImageFilter.SMOOTH),
    "filter_kernel5_rgba": lambda: _RGBA.filter(_K5),
    "enhance_sharpness_rgb": lambda: ImageEnhance.Sharpness(_RGB).enhance(1.6),
    "png_encode_photo_l1": lambda: png(_RGB, compress_level=1),
    "png_encode_photo_l6": lambda: png(_RGB_HALF),
    "png_encode_graphic": lambda: png(_GRAPHIC),
    "rotate_bicubic_rgb": lambda: _RGB.rotate(17, R.BICUBIC),
    "rotate_bilinear_rgba": lambda: _RGBA.rotate(-23, R.BILINEAR, expand=True),
    "control_affine_bicubic_l": lambda: _L.transform(_L.size, Image.Transform.AFFINE, _AFF, R.BICUBIC),
    "control_resize_lanczos": lambda: _RGB.resize((640, 360), R.LANCZOS),
}

out = {}
for name, fn in WORKLOADS.items():
    res = fn()
    data = res if isinstance(res, bytes) else res.tobytes()
    digest = hashlib.sha256(data).hexdigest()[:16]
    times = []
    for _ in range(5):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    out[name] = {"ms": statistics.median(times) * 1000, "hash": digest}
print(json.dumps(out))
