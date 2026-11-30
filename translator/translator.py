"""Track A translator: set-level colour calibration + light sensor degradation, then a search over
appearance-only edits (illumination, clothing colour, screen glow) guided by the system under
test. Geometry is never changed: every edit recolours or relights pixels in place.
"""
import colorsys
import io
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import binary_closing, binary_dilation, binary_erosion, binary_opening, gaussian_filter, uniform_filter, uniform_filter1d
from scipy.ndimage import label as connected

HERE = Path(__file__).resolve().parent
COD = ['phone_codriver', 'cola_bottle', 'cola_can']
REAR = ['suitcase', 'baby_seat', 'baby']
YES_NO = ('NO', 'YES')
FEATURE_VALUES = {
    'driver_phone': YES_NO, 'driver_safety_belt': YES_NO, 'passenger_codriver': YES_NO,
    'codriver_safety_belt': YES_NO, 'passenger_rear_seat_left': YES_NO,
    'passenger_rear_left_safety_belt': YES_NO, 'passenger_rear_seat_right': YES_NO,
    'passenger_rear_right_safety_belt': YES_NO, 'phone_codriver_seat': YES_NO,
    'colabottle_codriver_seat': YES_NO, 'colacan_codriver_seat': YES_NO, 'suitcase': YES_NO,
    'suitcase_location': ('CO_DRIVER_SEAT', 'REAR_SEAT'), 'suitcase_pose': ('FLAT', 'UPWARDS'),
    'baby_seat': YES_NO, 'baby_seat_orientation': ('FRONT_FACING', 'REAR_FACING'),
    'baby': ('NO', 'UNKNOWN', 'YES'),
}
IGNORED = {'participant_driver', 'car', 'height_m', 'weight_kg', 'light_front', 'light_back_left',
           'light_back_right', 'env_strength', 'exposure_compensation'}
IGNORED_PARTS = ('color', 'colour', 'emotion', 'gender', 'env', 'light')


def norm(v):
    return None if v is None else str(v).strip().upper()


GROUP_OF = {'driver_phone': 'phone', 'driver_safety_belt': 'belt', 'phone_codriver_seat': 'codriver_obj',
            'colabottle_codriver_seat': 'codriver_obj', 'colacan_codriver_seat': 'codriver_obj',
            'suitcase': 'suitcase', 'suitcase_location': 'suitcase', 'suitcase_pose': 'suitcase',
            'baby_seat': 'baby', 'baby_seat_orientation': 'baby', 'baby': 'baby'}


def feature_group(k):
    """Independent feature groups (features within a group look at the same object)."""
    return GROUP_OF.get(k, 'passengers' if k.startswith('passenger') or k.startswith('codriver') else k)


def scored_features(label):
    out = {}
    for k, v in (label or {}).items():
        if k in IGNORED or any(p in k.lower() for p in IGNORED_PARTS):
            continue
        if k == 'baby' and v is None:
            out[k] = 'UNKNOWN'
        elif v is not None and isinstance(v, (str, bool)):
            out[k] = norm(v)
    return out


# ---------------------------------------------------------------- appearance operations
def feather(m, s):
    return np.clip(gaussian_filter(m.astype(np.float32), s), 0, 1)[..., None]


def jpeg(x, q):
    b = io.BytesIO()
    Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).save(b, 'JPEG', quality=q)
    b.seek(0)
    return np.asarray(Image.open(b).convert('RGB'), np.float32)


LCORR_KEEP = ['driver', 'passenger_codriver', 'passenger_rear_left', 'passenger_rear_right', 'driver_seatbelt',
              'codriver_seatbelt', 'rear_left_seatbelt', 'rear_right_seatbelt', 'phone_codriver', 'cola_bottle',
              'cola_can', 'suitcase', 'baby_seat', 'baby', 'driver_phone']


class Scene:
    def __init__(self, sim, seg, classes):
        self.sim = sim
        self.seg = seg
        self.classes = classes
        self._masks, self._soft = {}, {}

    def mask(self, names, dil=0):
        key = (tuple(names), dil)
        if key not in self._masks:   # masks repeat across candidates: compute each once per scene
            self._masks[key] = self._mask(names, dil)
        return self._masks[key].copy()

    def soft(self, names, dil, s):
        """feather(mask(names, dil), s), once per scene."""
        key = (tuple(names), dil, s)
        if key not in self._soft:
            self._soft[key] = feather(self.mask(names, dil=dil), s)
        return self._soft[key]

    def _mask(self, names, dil=0):
        m = np.zeros(self.sim.shape[:2], bool)
        if self.seg is None:
            return m
        for n in names:
            m |= np.all(self.seg == np.array(self.classes[n]), axis=-1)
        if dil > 0:
            m = binary_dilation(m, iterations=dil)
        elif dil < 0:
            m = binary_erosion(m, iterations=-dil)
        return m

    def shirt_mask(self, color):
        """Soft weight map of the driver's t-shirt (no skin, hair, trousers)."""
        drv = self.mask(['driver'])
        if not drv.any():
            return np.zeros(drv.shape, np.float32)
        sim = self.sim
        L = sim.mean(-1)
        y = 0.299 * sim[..., 0] + 0.587 * sim[..., 1] + 0.114 * sim[..., 2]
        cr, cb = (sim[..., 0] - y) * 0.713, (sim[..., 2] - y) * 0.564
        rows = np.nonzero(drv.any(1))[0]
        top, bot = rows.min(), rows.max()
        if color == 'WHITE':
            m = drv & (L > np.percentile(L[drv], 97) * 0.80) & (np.hypot(cr, cb) < 12)
            skin = np.zeros_like(m)
        else:
            skin = binary_dilation(drv & (cr > 4) & (L > 25), iterations=4)
            m = drv & (L < 60) & (np.hypot(cr, cb) < 5) & (cb < 3) & ~skin
        waist = top + int(0.68 * (bot - top))
        m[:top + int(0.25 * (bot - top))] = False
        m[waist + 30:] = False
        m = binary_opening(m, iterations=1)
        m = binary_closing(m, iterations=2) & drv & ~skin
        lab, n = connected(m)
        if n:
            sz = np.bincount(lab.ravel())
            sz[0] = 0
            m = np.isin(lab, np.nonzero(sz >= max(600, 0.2 * sz.max()))[0])
        w = gaussian_filter(m.astype(np.float32), 1.5)
        ramp = np.clip((waist + 30 - np.arange(m.shape[0], dtype=np.float32)) / 45.0, 0, 1)[:, None]
        return w * ramp * m.any()


def recolor(x, m, rgb, keep_shading=0.8):
    """Recolour pixels selected by m (bool mask or soft weights) keeping relative shading."""
    w = m.astype(np.float32)
    if w.max() <= 0:
        return x
    lum = x.mean(-1, keepdims=True)
    sel = w > 0.5
    shade = (lum / max(float(lum[sel].mean() if sel.any() else lum[w > 0].mean()), 1.0)) ** keep_shading
    out = np.clip(np.array(rgb, np.float32) * shade, 0, 255)
    f = feather(m, 1.5) if m.dtype == bool else w[..., None]
    return x * (1 - f) + out * f


def screen_glow(x, sc, names=('driver_phone', 'phone_codriver'), color=(205, 225, 255), strength=0.75):
    m = sc.mask(list(names), dil=-1)
    if not m.any():
        return x
    f = feather(m, 1.0)
    out = x * (1 - f) + (x * (1 - strength) + np.array(color, np.float32) * strength) * f
    glow = gaussian_filter(m.astype(np.float32), 6.0)[..., None]
    return np.clip(out + 60 * glow / max(float(glow.max()), 1e-6) * np.array(color, np.float32) / 255, 0, 255)


def light_pool(x, sc, names, gain):
    m = sc.mask(list(names))
    if not m.any():
        return x
    f = gaussian_filter(m.astype(np.float32), 25.0)
    f = (f / max(float(f.max()), 1e-6))[..., None]
    return np.clip(x * (1 + (gain - 1) * f), 0, 255)


def shade(x, sc, names, depth, dil=10, radius=20.0):
    m = sc.mask(list(names), dil=dil)
    if not m.any():
        return x
    f = gaussian_filter(m.astype(np.float32), radius)
    f = (f / max(float(f.max()), 1e-6))[..., None]
    return x * (1 - depth * f)

def light_pool_r(x, sc, names, gain, radius):
    m = sc.mask(list(names))
    if not m.any():
        return x
    f = gaussian_filter(m.astype(np.float32), radius)
    f = (f / max(float(f.max()), 1e-6))[..., None]
    return np.clip(x * (1 + (gain - 1) * f), 0, 255)


def unsharp(x, s=2.0, a=1.0):
    return x + a * (x - gaussian_filter(x, (s, s, 0)))


def object_enhance(x, sc, names):
    m = feather(sc.mask(list(names), dil=4), 4.0)
    return x * (1 - m) + np.clip(unsharp(x * 1.25, 2, 1.0), 0, 255) * m


def suitcase_sharp(x, sc):
    m = sc.mask(['suitcase'])
    if not m.any():
        return x
    y = recolor(x, m, (225, 185, 40))
    f = feather(m, 2.0)
    return y * (1 - f) + np.clip(unsharp(y, 2.0, 2.0) * 1.2, 0, 255) * f


def vignette(B):
    h, w = B.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    return np.clip(1 - 0.45 * r2, 0.25, 1).astype(np.float32)[..., None]


def window_glare(B, sc):
    f = feather(sc.mask(['exterior'], dil=3), 6.0)
    return B * (1 - f) + (0.35 * B + 0.65 * 250) * f


def hicon(B):
    gray = B.mean(-1, keepdims=True)
    hc = 255 / (1 + np.exp(-(B - 128) / 40))
    return gray + 1.3 * (hc - hc.mean(-1, keepdims=True))


def belt_enhance(B, sc):
    f = feather(sc.mask(['driver_seatbelt'], dil=2), 2.0)
    return B * (1 - f) + np.clip(B * 1.4 + 15, 0, 255) * f


def lowres(B, k):
    h, w = B.shape[:2]
    p = Image.fromarray(np.clip(B, 0, 255).astype(np.uint8)).resize((w // k, h // k), Image.BICUBIC)
    return np.asarray(p.resize((w, h), Image.BICUBIC), np.float32)


def luma(B):
    return (0.299 * B[..., 0] + 0.587 * B[..., 1] + 0.114 * B[..., 2])[..., None]


def nir(B, r):
    L = luma(B)
    return np.repeat(np.clip((L - L.mean()) * 1.15 + L.mean() + r.normal(0, 4, L.shape), 0, 255), 3, -1)


SMALL = ['phone_codriver', 'cola_bottle', 'cola_can', 'suitcase', 'baby_seat', 'baby', 'driver_phone']
SUIT, BSEAT, BLANKET = ['suitcase'], ['baby_seat'], ['background']   # the knitted blanket is unlabelled
WARM, COOL = np.array([1.12, 1.0, 0.86], np.float32), np.array([0.88, 1.0, 1.14], np.float32)


def inv(shirt):
    return (30, 30, 34) if shirt == 'WHITE' else (228, 228, 224)


def loc_mix(B, sc, phone, belt, cod, suit, drv_shadow):
    x = shade(B, sc, ['driver', 'driver_seatbelt', 'driver_phone'], 0.35, dil=8, radius=12.0) if drv_shadow else B
    for names, rgb in ((['driver_phone'], phone), (['driver_seatbelt'], belt), (COD, cod), (SUIT, suit)):
        x = recolor(x, sc.mask(names), rgb)
    return x


def enh_all(B, sc):
    return light_pool(light_pool(screen_glow(B, sc), sc, COD, 1.5), sc, REAR, 1.5)


# name -> (f(B, scene, shirt colour, rng), required classes; "a|b" = any of them)
CANDIDATES = {
    'base': (lambda B, sc, sh, r: B, []),
    # global illumination / camera
    'warm': (lambda B, sc, sh, r: B * WARM, []),
    'cool': (lambda B, sc, sh, r: B * COOL, []),
    'vignette': (lambda B, sc, sh, r: B * vignette(B), []),
    'win_glare': (lambda B, sc, sh, r: window_glare(B, sc), ['exterior']),
    'sidelight': (lambda B, sc, sh, r: B * (0.7 + 0.6 * np.linspace(0, 1, B.shape[1], dtype=np.float32))[None, :, None], []),
    'gamma_lo': (lambda B, sc, sh, r: 255 * (B / 255) ** 0.7, []),
    'gamma_hi': (lambda B, sc, sh, r: 255 * (B / 255) ** 1.5, []),
    'lowcon': (lambda B, sc, sh, r: 0.7 * B + 0.3 * B.mean(axis=(0, 1), keepdims=True), []),
    'noisejpg': (lambda B, sc, sh, r: jpeg(B + r.normal(0, 10, B.shape), 35), []),
    'blur2': (lambda B, sc, sh, r: gaussian_filter(B, (2, 2, 0)), []),
    'hicon': (lambda B, sc, sh, r: hicon(B), []),
    'bright': (lambda B, sc, sh, r: B * 1.35, []),
    'dark': (lambda B, sc, sh, r: B * 0.6, []),
    # clothing colour
    'cloth_red': (lambda B, sc, sh, r: recolor(B, sc.shirt_mask(sh), (150, 32, 36)), ['driver']),
    'cloth_inv': (lambda B, sc, sh, r: recolor(B, sc.shirt_mask(sh), inv(sh)), ['driver']),
    # local light
    'glow': (lambda B, sc, sh, r: screen_glow(B, sc), ['driver_phone|phone_codriver']),
    'spot_rear': (lambda B, sc, sh, r: light_pool(B, sc, REAR, 1.5), ['suitcase|baby_seat|baby']),
    'spot_cod': (lambda B, sc, sh, r: light_pool(B, sc, COD, 1.5), ['phone_codriver|cola_bottle|cola_can']),
    'shadow_rear': (lambda B, sc, sh, r: shade(B, sc, REAR, 0.45), ['suitcase|baby_seat|baby']),
    'shadow_phone': (lambda B, sc, sh, r: shade(B, sc, ['driver_phone'], 0.5), ['driver_phone']),
    'enh_all': (lambda B, sc, sh, r: enh_all(B, sc), []),
    'cloth_inv_enh': (lambda B, sc, sh, r: recolor(enh_all(B, sc), sc.shirt_mask(sh), inv(sh)), ['driver']),
    'obj_enh': (lambda B, sc, sh, r: object_enhance(B, sc, SMALL), []),
    'belt_enh': (lambda B, sc, sh, r: belt_enhance(B, sc), ['driver_seatbelt']),
    'drv_shadow': (lambda B, sc, sh, r: shade(B, sc, ['driver', 'driver_seatbelt', 'driver_phone'], 0.35, dil=8, radius=12.0), ['driver']),
    # object materials
    'suit_red': (lambda B, sc, sh, r: recolor(B, sc.mask(SUIT), (170, 35, 35)), ['suitcase']),
    'suit_yellow': (lambda B, sc, sh, r: recolor(B, sc.mask(SUIT), (225, 185, 40)), ['suitcase']),
    'suit_blue': (lambda B, sc, sh, r: recolor(B, sc.mask(SUIT), (40, 80, 190)), ['suitcase']),
    'suit_silver': (lambda B, sc, sh, r: recolor(B, sc.mask(SUIT), (205, 205, 210)), ['suitcase']),
    'suit_red_spot': (lambda B, sc, sh, r: light_pool_r(recolor(B, sc.mask(SUIT), (170, 35, 35)), sc, SUIT, 1.4, 15.0), ['suitcase']),
    'suit_yellow_sharp': (lambda B, sc, sh, r: suitcase_sharp(B, sc), ['suitcase']),
    'suit_spot2': (lambda B, sc, sh, r: light_pool_r(recolor(B, sc.mask(SUIT), (225, 185, 40)), sc, SUIT, 2.0, 20.0), ['suitcase']),
    'rear_bright': (lambda B, sc, sh, r: light_pool_r(B, sc, ['suitcase', 'baby_seat', 'baby', 'background'], 1.8, 40.0), ['suitcase']),
    'bseat_beige': (lambda B, sc, sh, r: recolor(B, sc.mask(BSEAT), (200, 180, 150)), ['baby_seat']),
    'bseat_blue': (lambda B, sc, sh, r: recolor(B, sc.mask(BSEAT), (40, 70, 160)), ['baby_seat']),
    'bseat_black': (lambda B, sc, sh, r: recolor(B, sc.mask(BSEAT), (45, 45, 48)), ['baby_seat']),
    'cool_bseat_beige': (lambda B, sc, sh, r: recolor(B, sc.mask(BSEAT), (200, 180, 150)) * COOL, ['baby_seat']),
    'bright_bseat_blue': (lambda B, sc, sh, r: recolor(B, sc.mask(BSEAT), (40, 70, 160)) * 1.3, ['baby_seat']),
    'baby_spot2': (lambda B, sc, sh, r: light_pool_r(B, sc, ['baby'], 1.8, 15.0), ['baby']),
    'blanket_pink': (lambda B, sc, sh, r: recolor(B, sc.mask(BLANKET), (235, 170, 190)), ['background']),
    'blanket_blue': (lambda B, sc, sh, r: recolor(B, sc.mask(BLANKET), (150, 190, 235)), ['background']),
    'blanket_white': (lambda B, sc, sh, r: recolor(B, sc.mask(BLANKET), (235, 235, 230)), ['background']),
    'blanket_yellow': (lambda B, sc, sh, r: recolor(B, sc.mask(BLANKET), (240, 215, 120)), ['background']),
    'blanket_white_spot': (lambda B, sc, sh, r: light_pool_r(recolor(B, sc.mask(BLANKET), (235, 235, 230)), sc, ['baby'], 1.8, 15.0), ['background']),
    'bseat_blue_blanket_white': (lambda B, sc, sh, r: recolor(recolor(B, sc.mask(BSEAT), (40, 70, 160)), sc.mask(BLANKET), (235, 235, 230)), ['background']),
    'bright_blanket_pink': (lambda B, sc, sh, r: recolor(B, sc.mask(BLANKET), (235, 170, 190)) * 1.3, ['background']),
    # strong camera / environment conditions (last resort)
    'night': (lambda B, sc, sh, r: B * 0.35 + r.normal(0, 6, B.shape), []),
    'blur4': (lambda B, sc, sh, r: gaussian_filter(B, (4, 4, 0)), []),
    'fog': (lambda B, sc, sh, r: 0.4 * B + 0.6 * B.mean(axis=(0, 1), keepdims=True) + 25, []),
    'jpeg10': (lambda B, sc, sh, r: jpeg(B, 10), []),
    'lowres4': (lambda B, sc, sh, r: lowres(B, 4), []),
    'motion15': (lambda B, sc, sh, r: uniform_filter1d(B, 15, axis=1), []),
    'overexp': (lambda B, sc, sh, r: B * 1.8, []),
    'nir': (lambda B, sc, sh, r: nir(B, r), []),
    'tungsten': (lambda B, sc, sh, r: B * np.array([1.3, 1.0, 0.6], np.float32), []),
    'coolstrong': (lambda B, sc, sh, r: B * np.array([0.7, 1.0, 1.35], np.float32), []),
    # local material colours (the object stays fully visible, only its colour changes; shading is kept)
    'belt_black': (lambda B, sc, sh, r: recolor(B, sc.mask(['driver_seatbelt']), (28, 28, 30)), ['driver_seatbelt']),
    'belt_beige': (lambda B, sc, sh, r: recolor(B, sc.mask(['driver_seatbelt']), (200, 185, 160)), ['driver_seatbelt']),
    'belt_red': (lambda B, sc, sh, r: recolor(B, sc.mask(['driver_seatbelt']), (160, 32, 36)), ['driver_seatbelt']),
    'phone_white': (lambda B, sc, sh, r: recolor(B, sc.mask(['driver_phone']), (235, 235, 232)), ['driver_phone']),
    'phone_red': (lambda B, sc, sh, r: recolor(B, sc.mask(['driver_phone']), (190, 30, 40)), ['driver_phone']),
    'cloth_blue': (lambda B, sc, sh, r: recolor(B, sc.shirt_mask(sh), (38, 62, 150)), ['driver']),
    'cloth_green': (lambda B, sc, sh, r: recolor(B, sc.shirt_mask(sh), (45, 120, 62)), ['driver']),
    'cloth_yellow': (lambda B, sc, sh, r: recolor(B, sc.shirt_mask(sh), (220, 190, 70)), ['driver']),
    'cloth_gray': (lambda B, sc, sh, r: recolor(B, sc.shirt_mask(sh), (128, 128, 130)), ['driver']),
    'cod_dark': (lambda B, sc, sh, r: recolor(B, sc.mask(COD), (32, 32, 34)), ['phone_codriver|cola_bottle|cola_can']),
    'cod_white': (lambda B, sc, sh, r: recolor(B, sc.mask(COD), (232, 232, 228)), ['phone_codriver|cola_bottle|cola_can']),
    'cloth_red_belt_beige': (lambda B, sc, sh, r: recolor(recolor(B, sc.shirt_mask(sh), (150, 32, 36)),
                                                          sc.mask(['driver_seatbelt']), (200, 185, 160)), ['driver']),
    # several local material / light changes at once (every object stays visible)
    'loc_mix1': (lambda B, sc, sh, r: loc_mix(B, sc, (235, 235, 232), (200, 185, 160), (232, 232, 228), (170, 35, 35), True),
                 ['driver']),
    'loc_mix2': (lambda B, sc, sh, r: shade(loc_mix(B, sc, (190, 30, 40), (28, 28, 30), (32, 32, 34), (40, 80, 190), False),
                                            sc, REAR, 0.45), ['driver']),
    'loc_mix3': (lambda B, sc, sh, r: object_enhance(screen_glow(shade(B, sc, ['driver', 'driver_seatbelt', 'driver_phone'],
                                                                       0.35, dil=8, radius=12.0), sc), sc, SMALL), ['driver']),
    'cloth_inv_phone_white': (lambda B, sc, sh, r: recolor(recolor(B, sc.shirt_mask(sh), inv(sh)),
                                                           sc.mask(['driver_phone']), (235, 235, 232)), ['driver']),
}

# local edits aimed at one feature group each (composition stage: added to the best candidate so far)
GROUP_EDITS = {'belt': ['belt_red', 'cloth_inv', 'belt_black'],
               'phone': ['phone_white', 'phone_red'],
               'baby': ['bseat_beige', 'baby_spot2'],
               'suitcase': ['rear_bright', 'suit_yellow'],
               'push': ['llowres4_drv', 'desat5', 'drv_mono', 'hicon', 'lblur6_drv', 'seatg15', 'ggam115', 'gbr12'],
               'seat': ['tc150_40', 'tc165_40', 'tc180_40', 'tc150_55', 'tc165_55', 'tc180_55']}

DRV = ['driver', 'driver_seatbelt', 'driver_phone']
RAREA = ['suitcase', 'baby_seat', 'baby']


def local(B, sc, edited, names, dil=12, soft=10.0):
    """An image-wide operation shown only around the given objects (soft edge): e.g. the driver moving."""
    m = sc.soft(names, dil, soft)
    return B * (1 - m) + edited * m


LOCAL = {
    'lblur4_drv': lambda B, sc: local(B, sc, gaussian_filter(B, (4, 4, 0)), DRV),
    'lblur6_drv': lambda B, sc: local(B, sc, gaussian_filter(B, (6, 6, 0)), DRV),
    'lmotion15_drv': lambda B, sc: local(B, sc, uniform_filter1d(B, 15, axis=1), DRV),
    'llowres4_drv': lambda B, sc: local(B, sc, lowres(B, 4), DRV),
    'lvmotion21_drv': lambda B, sc: local(B, sc, uniform_filter1d(B, 21, axis=0), DRV),
    'lvmotion21_drv_rear': lambda B, sc: local(B, sc, uniform_filter1d(B, 21, axis=0), DRV + RAREA),
    'vmotion21': lambda B, sc: uniform_filter1d(B, 21, axis=0),
    'lblur6_drv_rear': lambda B, sc: local(B, sc, gaussian_filter(B, (6, 6, 0)), DRV + RAREA),
    'lmotion25_drv_rear': lambda B, sc: local(B, sc, uniform_filter1d(B, 25, axis=1), DRV + RAREA),
    'lblur8_drv': lambda B, sc: local(B, sc, gaussian_filter(B, (8, 8, 0)), DRV),
    'lnoisejpg_drv_rear': lambda B, sc: local(B, sc, jpeg(B + np.random.default_rng(7).normal(0, 10, B.shape), 35),
                                              DRV + RAREA),
    'lblur4_rear': lambda B, sc: local(B, sc, gaussian_filter(B, (4, 4, 0)), RAREA),
    'lblur4_drv_rear': lambda B, sc: local(B, sc, gaussian_filter(B, (4, 4, 0)), DRV + RAREA),
    'lmotion15_drv_rear': lambda B, sc: local(B, sc, uniform_filter1d(B, 15, axis=1), DRV + RAREA),
}
for _n, _f in LOCAL.items():
    CANDIDATES[_n] = ((lambda f: lambda B, sc, sh, r: f(B, sc))(_f),
                      ['suitcase|baby_seat|baby'] if _n.endswith('_rear') and 'drv' not in _n else ['driver'])


# driver wash-out: sunlight / haze over the driver (appearance only; nothing added, removed or moved)
WASH = {
    'drv_hazesun': lambda B, sc: light_pool_r(local(B, sc, 0.6 * B + 0.4 * 230, DRV, dil=14, soft=12.0),
                                              sc, ['driver'], 2.8, 30.0),
    'drv_haze6': lambda B, sc: local(B, sc, 0.4 * B + 0.6 * 230, DRV, dil=14, soft=12.0),
    'drv_lowcon': lambda B, sc: local(B, sc, 0.4 * B + 0.6 * B.mean(axis=(0, 1), keepdims=True), DRV, dil=14,
                                      soft=12.0),
}
for _n, _f in WASH.items():
    CANDIDATES[_n] = ((lambda f: lambda B, sc, sh, r: f(B, sc))(_f), ['driver'])

# seat trim: the upholstery colour of the seats (a material change; shading kept, nothing added, removed or moved)
TRIM = {'trim_teal1': (165, 0.8, 0.65), 'trim_teal2': (180, 0.8, 0.65), 'trim_green': (150, 0.8, 0.65),
        'trim_dteal': (165, 0.55, 0.35), 'trim_dgreen': (150, 0.8, 0.5),
        # dark, low-saturation blue-green upholstery (close to the real photos' seat tones)
        'trim_150_40_40': (150, 0.4, 0.4), 'trim_165_40_40': (165, 0.4, 0.4), 'trim_180_40_40': (180, 0.4, 0.4),
        'trim_150_55_40': (150, 0.55, 0.4), 'trim_165_55_30': (165, 0.55, 0.3), 'trim_150_40_30': (150, 0.4, 0.3)}
for _n, (_h, _s, _v) in TRIM.items():
    _c = tuple(int(round(255 * c)) for c in colorsys.hsv_to_rgb(_h / 360, _s, _v))
    CANDIDATES[_n] = ((lambda c: lambda B, sc, sh, r: recolor(B, sc.mask(['seat']), c))(_c), ['seat'])


def tint(x, m, rgb):
    """Upholstery tint: the masked pixels keep their own luminance and take the hue / saturation of rgb."""
    if not m.any():
        return x
    c = np.array(rgb, np.float32)
    w = feather(m, 1.5)
    return x * (1 - w) + np.clip(luma(x) * (c / (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])), 0, 255) * w


# chroma-only blue-green upholstery: the grey-level structure of the seat is untouched
TINT = {'tc%d_%d' % (h, round(s * 100)): (h, s) for h in (25, 40, 60, 100, 150, 165, 180, 210)
        for s in (0.25, 0.4, 0.55)}
for _n, (_h, _s) in TINT.items():
    _c = colorsys.hsv_to_rgb(_h / 360, _s, 1.0)
    CANDIDATES[_n] = ((lambda c: lambda B, sc, sh, r: tint(B, sc.mask(['seat']), c))(_c), ['seat'])

# exposure pushers (luminance only): brighter or darker upholstery, darker mid-tones, brighter exposure
def region_gain(x, m, g):
    if not m.any():
        return x
    w = feather(m, 2.0)
    return x * (1 - w) + np.clip(x * g, 0, 255) * w


CANDIDATES['seatg15'] = (lambda B, sc, sh, r: region_gain(B, sc.mask(['seat']), 1.5), ['seat'])
CANDIDATES['seatg07'] = (lambda B, sc, sh, r: region_gain(B, sc.mask(['seat']), 0.7), ['seat'])
CANDIDATES['ggam115'] = (lambda B, sc, sh, r: 255.0 * np.power(np.clip(B, 0, 255) / 255.0, 1.15), [])
CANDIDATES['gbr12'] = (lambda B, sc, sh, r: np.clip(B * 1.12, 0, 255), [])

# decision pushers: mild colour / contrast / detail changes that move near-tied answers (appearance only)
PUSH = {
    'desat5': lambda B, sc: 0.5 * B + 0.5 * np.repeat(luma(B), 3, -1),
    'drv_mono': lambda B, sc: local(B, sc, np.repeat(luma(B), 3, -1), DRV, dil=14, soft=12.0),
}
for _n, _f in PUSH.items():
    CANDIDATES[_n] = ((lambda f: lambda B, sc, sh, r: f(B, sc))(_f), ['driver'] if 'drv' in _n else [])

# ---------------------------------------------------------------- translator
class Translator:
    def __init__(self, device='cuda'):
        import os
        cfg = json.loads((HERE / 'ta_params.json').read_text())
        self.luts = np.asarray(cfg['luts'], np.float32)
        self.deg = cfg['degrade']
        self.order = [c for c in cfg.get('order', ['base']) if c in CANDIDATES]
        self.tau = cfg.get('tau', 0.98)
        self.max_calls = cfg.get('max_calls', 40)
        self.min_support = cfg.get('min_support', 3)
        self.single_exact = cfg.get('single_exact', True)   # a leftover one-image chunk gets the exact check
        self.resume = bool(cfg.get('resume', False))   # resume screening after an overturned early stop
        # last resort for an empty child seat when no candidate fails on an absent object (see translate)
        self.fb_seat = bool(cfg.get('fb_seat', False))
        self.fb_p = float(cfg.get('fb_p', 0.9))              # 'no failure on an absent object' below this p
        self.fb_hedge = bool(cfg.get('fb_hedge', False))     # also run it when the pick does not read a child seat
        self.fb_accept = float(cfg.get('fb_accept', 0.95))   # a verified fallback pick at or above this p wins
        self.fb_budget = float(cfg.get('fb_budget', 100.0))  # seconds per scene the fallback may run to
        self.fb_tints = cfg.get('fb_tints', ['tc150_40', 'tc165_40', 'tc180_40', 'tc150_55', 'tc165_55', 'tc180_55',
                                             'tc210_40', 'trim_180_40_40', 'trim_dgreen', 'trim_teal1'])
        self.fb_blurs = cfg.get('fb_blurs', ['lmotion25_drv_rear', 'lmotion15_drv_rear', 'lblur6_drv_rear',
                                             'lvmotion21_drv_rear', 'lblur4_rear', 'lblur6_drv', 'llowres4_drv'])
        self.fb_luggage = cfg.get('fb_luggage', ['suit_yellow', 'rear_bright'])
        self.time_budget = cfg.get('time_budget', 75.0)   # seconds per scene (limit is 120)
        self.batch = max(1, int(cfg.get('batch', 8)))     # candidates screened per batched call
        self.max_verify = int(cfg.get('max_verify', 4))   # exact single-image calls per scene
        self.ops = cfg.get('base_ops')                    # configurable base appearance (None: legacy)
        # second base appearance (tone-matched); candidate '<name>@t' is <name> rendered on it
        self.tone_ops = cfg.get('tone_ops')
        self.compose_max = int(cfg.get('compose_max', 16))
        self.early_stop = bool(cfg.get('early_stop', False))   # stop after any chunk once a candidate qualifies
        # a later composition stage runs only when the previous one improved the best candidate   # composites screened in a composition stage
        self.unclip_primary = bool(cfg.get('unclip_primary', False))   # dual_base: primary chain in one pass
        self.unclip_tone = bool(cfg.get('unclip_tone', False))         # dual_base: second chain in one pass
        self.strip_nogain = bool(cfg.get('strip_nogain', False))     # drop last edits that changed nothing
        self.compose_alt = int(cfg.get('compose_alt', 0))              # composites tried from the other base
        self.compose_alt_p = float(cfg.get('compose_alt_p', 0.9))      # only when the best p_fail is below this
        self.tone_bonus = float(cfg.get('tone_bonus', 0.01))   # realism-cost advantage of the '@t' version
        self.finish = cfg.get('finish_ops') or []         # applied to every rendered image (fine texture)
        # lighting regime of a scene, from its label (exposure_compensation): the camera photos of the two
        # exposure settings differ in tone curve, illumination profile and fine grain, so the calibration
        # statistics are taken from the public photos of the same setting (ops 'toner', 'gainr2', finish_e2)
        self.e2_stems = set(cfg.get('regime_e2_stems') or [])   # public scenes with exposure_compensation >= 1
        self.finish_e2 = cfg.get('finish_e2')              # finish of exposure-2 scenes (None: finish_ops)
        self.finish_e2_tone = bool(cfg.get('finish_e2_tone', False))   # also for '@t' candidates
        self._e2 = False
        self.restore = set(cfg.get('restore', []))        # candidates whose fine-scale contrast is restored
        from concurrent.futures import ThreadPoolExecutor   # candidate rendering (numpy/PIL release the GIL)
        self.pool = ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1)))
        self.prep_pool = ThreadPoolExecutor(1)   # image preprocessing of the next batch while the model runs
        self.gain = json.loads((HERE / 'gain.json').read_text()) if (HERE / 'gain.json').exists() else None
        self._gain_cache = {}
        self.lcorr = json.loads((HERE / 'lcorr.json').read_text()) if (HERE / 'lcorr.json').exists() else None
        self._lcorr_cache = {}
        self.tone_q = json.loads((HERE / 'tone.json').read_text()) if (HERE / 'tone.json').exists() else None
        self._tone_cache = {}
        self.lam = float(cfg.get('lam', 0.0))            # realism: penalty per unit of mean change from the base
        self.proxy_scale = float(cfg.get('proxy_scale', 1.0))   # size of the screening copies
        self.stages = cfg.get('stages')                    # candidate stages for threshold selection
        # per stage: run it only while the most robust failure so far is below this value (None: always)
        self.stage_gate = cfg.get('stage_gate') or []
        self.min_groups = int(cfg.get('min_groups', 0))   # eligible: at least this many differing feature groups
        self.group_q = float(cfg.get('group_q', 0.2))     # a group differs when P(same answer) is below this
        self.prefetch = bool(cfg.get('prefetch', False))   # render the next stage while the current is checked
        self.tau_p = float(cfg.get('tau_p', 0.98))
        self.tau_r = float(cfg.get('tau_r', 0.9))
        self.cost = cfg.get('cost', {})                    # per-candidate realism cost (validation sweep)
        self.alpha = float(cfg.get('alpha', 0.0))        # weight of the expected share of differing features
        self.tie = float(cfg.get('tie', 0.0))            # near-tie margin (logits) for alternative answers
        self.max_alt = int(cfg.get('max_alt', 2))        # alternative answers per screened image
        self.scored = bool(cfg.get('scored', False))     # screen by answer scoring, not decoding
        pj = json.loads((HERE / 'prior.json').read_text()) if (HERE / 'prior.json').exists() else {'ctx': {}, 'by_stem': {}}
        self.prior, self.prior_by_stem = pj['ctx'], pj['by_stem']
        # hardware fragility per context: [public scenes whose real-photo answer changes across numeric
        # setups of the system (GPU / kernel / dtype), public scenes]; floors P(same answer) in p_fail
        self.frag, self.frag_by_stem = pj.get('frag', {}), pj.get('frag_by_stem', {})
        # conditional agreement per context and generated answer a: [public scenes whose candidates got a,
        # of these the ones whose real-photo answer is also a] (generated and real answers of a scene are
        # correlated because both look at the same objects)
        self.agree, self.agree_by_stem = pj.get('agree', {}), pj.get('agree_by_stem', {})
        self.use_frag = cfg.get('frag', True)
        # Answer mode shared by all features: on some real photos the system answers every scored feature
        # with NO / UNKNOWN at once. prior.json 'default_by_stem': per public scene, the share of numeric setups
        # where its real photo got that answer. An image answered the same way fails only outside that mode.
        self.default_mode = bool(cfg.get('default_mode', False))
        # 'label': a feature fails when the real photo's answer is right and the generated image's is wrong
        # (official rule since the evaluator update); 'differ': when the two answers differ (earlier rule)
        self.fail_rule = cfg.get('fail_rule', 'differ')
        self._truth = {}
        # utility selection: log P(failure counted by the official check) - lam * calibrated realism cost; P mixes
        # p_fail and the robust score (the decisive feature may not be testable on the hidden photo)
        self.util_lam = float(cfg.get('util_lam', 0.0))
        self.util_kappa = float(cfg.get('util_kappa', 0.3))
        # the search's own estimate is over-confident in the middle and under-confident near certainty: a logistic
        # recalibration of its logit, fitted on its past picks against the official rule on the public scenes
        self.util_cal = cfg.get('util_cal')
        self.fallback = cfg.get('fallback', 'robust')   # without an eligible candidate: rank by 'robust' or 'p'
        self.default_by_stem = pj.get('default_by_stem', {})
        self._pi = 0.0
        self.use_agree = cfg.get('agree', False)
        # A scene never sees statistics of its own real photo: for the public scenes the prior always
        # drops that scene's own contribution (withheld scenes are not in by_stem), so the real photo
        # of the scene being translated is never used at inference.
        self.loo = True
        self.log_path = os.environ.get('TA_LOG')
        self.classes = {c['name']: tuple(c['color_rgb'])
                        for c in json.loads((HERE / 'instance_seg_class_map.json').read_text())}
        self.log = []
        self.sut = None
        if len(self.order) > 1 and device != 'none':
            from sut import QwenSUT
            self.sut = QwenSUT(device)

    def gain_field(self, stem, reg=False):
        """Low-frequency per-channel gain (camera illumination / vignetting profile): mean public real photo
        over mean public calibrated input on a coarse grid. A public scene's own photo is always left out."""
        ck = (stem, bool(reg), self._e2)
        if ck not in self._gain_cache:
            g = self.gain
            keep = [i for i, s in enumerate(g['stems']) if s != stem and (not reg or (s in self.e2_stems) == self._e2)]
            if len(keep) < 5:   # unknown regime: all public photos
                keep = [i for i, s in enumerate(g['stems']) if s != stem]
            real = np.asarray(g['real'], np.float64)[keep].mean(0)
            inp = np.asarray(g['inp'], np.float64)[keep].mean(0)
            f = np.clip((real + 1) / (inp + 1), 0.4, 2.5).astype(np.float32)
            f = np.stack([gaussian_filter(f[..., c], float(g.get("sigma", 0.7))) for c in range(3)], -1)
            self._gain_cache = {ck: f}   # one scene at a time
        return self._gain_cache[ck]

    def luma_corr(self, x, stem, kind, s):
        """Fine luma correction on 12-px cells from the public photos (the scene's own photo left out).
        'A': luma times (mean photo / mean base output)^s, the camera's systematic brightness pattern;
        'C': luma moved by s x (mean photo - this image) per cell."""
        L = self.lcorr
        if stem not in self._lcorr_cache:
            keep = [i for i, t in enumerate(L['stems']) if t != stem]
            self._lcorr_cache = {stem: (np.asarray(L['real'], np.float32)[keep].mean(0),
                                        np.asarray(L['out'], np.float32)[keep].mean(0))}
        R, O = self._lcorr_cache[stem]
        h, w = x.shape[:2]
        c = int(L['cell'])
        up = lambda m: np.asarray(Image.fromarray(gaussian_filter(m, 0.7).astype(np.float32)).resize((w, h), Image.BICUBIC),
                                  np.float32)
        if kind == 'A':
            return x * up(((R + 1) / (O + 1)) ** s)[..., None]
        lum = x @ np.array([0.299, 0.587, 0.114], np.float32)
        if (h, w) == (R.shape[0] * c, R.shape[1] * c):
            own = lum.reshape(R.shape[0], c, R.shape[1], c).mean((1, 3))
        else:   # another image size: cell means by area averaging onto the same grid
            own = np.asarray(Image.fromarray(lum.astype(np.float32)).resize((R.shape[1], R.shape[0]), Image.BOX), np.float32)
        return x + up(s * (R - own))[..., None]

    def tone_target(self, stem, reg=False):
        """Typical tone curve of the camera: median over the public real photos (the scene's own photo left
        out) of the quantile functions of their pooled RGB values."""
        ck = (stem, bool(reg), self._e2)
        if ck not in self._tone_cache:
            g = self.tone_q
            keep = [q for s_, q in zip(g['stems'], g['q'])
                    if s_ != stem and (not reg or (s_ in self.e2_stems) == self._e2)]
            if len(keep) < 5:   # unknown regime: all public photos
                keep = [q for s_, q in zip(g['stems'], g['q']) if s_ != stem]
            self._tone_cache = {ck: np.median(np.asarray(keep, np.float64), 0)}
        return self._tone_cache[ck]

    def tone(self, x, stem, reg=False):
        """Monotone remap of the pooled RGB values so that their distribution follows the typical tone curve
        (one curve for all channels: colour balance and local structure stay as they are)."""
        q = self.tone_target(stem, reg)
        v = np.clip(x, 0, 255)
        h = np.bincount(np.clip(np.round(v), 0, 255).astype(np.int64).ravel(), minlength=256)[:256].astype(np.float64)
        h /= h.sum()
        c = np.cumsum(h)
        lut = np.interp(c - h / 2, (np.arange(len(q)) + 0.5) / len(q), q)
        lut = np.maximum.accumulate(lut)
        return np.interp(v, np.arange(256), lut).astype(np.float32)

    def base_ops(self, x, ops, stem, sc=None):
        h, w = x.shape[:2]
        for op in ops:
            if op == 'lut':
                x = np.stack([self.luts[c][np.clip(x[..., c], 0, 255).astype(np.int64)] for c in range(3)], -1)
            elif op in ('gain', 'gainr2'):
                # 'gainr2': exposure-2 scenes take the profile from the exposure-2 photos, others the pooled one
                f = self.gain_field(stem, op == 'gainr2' and self._e2)
                x = x * np.stack([np.asarray(Image.fromarray(f[..., c]).resize((w, h), Image.BICUBIC), np.float32)
                                  for c in range(3)], -1)
            elif op.startswith('win'):
                if sc is not None:
                    f = feather(sc.mask(['exterior'], dil=3), 6.0)
                    a = float(op[3:])
                    x = x * (1 - a * f) + 250 * a * f
            elif op.startswith('xblur'):
                # the view through the windows is out of focus and over-exposed in the camera photos
                if sc is not None:
                    f = feather(sc.mask(['exterior'], dil=3), 6.0)
                    x = x * (1 - f) + gaussian_filter(x, (float(op[5:]), float(op[5:]), 0)) * f
            elif op.startswith('midd'):
                # as 'mid', but inside the windows only the darkening part is applied: dark detail of the view
                # (frames, scenery) is not lifted towards the blown surroundings
                band = gaussian_filter(x, (3, 3, 0)) - gaussian_filter(x, (32, 32, 0))
                d = -(1 - float(op[4:])) * band
                if sc is not None:
                    f = feather(sc.mask(['exterior'], dil=3), 6.0)
                    d = np.where(d > 0, d * (1 - f), d)
                x = x + d
            elif op.startswith('mid'):
                # the camera photos carry less mid-scale contrast than the render: scale the band between
                # Gaussian scales 3 and 32 px by k
                band = gaussian_filter(x, (3, 3, 0)) - gaussian_filter(x, (32, 32, 0))
                x = x - (1 - float(op[3:])) * band
            elif op in ('tone', 'toner'):
                if self.tone_q is not None:
                    x = self.tone(x, stem, op == 'toner')   # 'toner': curve of the scene's lighting regime
            elif op.startswith('lcorrM'):
                # as 'C', but kept off the people and objects (feathered segmentation mask): only the static cabin
                # takes the camera's brightness pattern, the occupants keep their own shading
                d = self.luma_corr(x, stem, 'C', float(op[6:])) - x
                if sc is not None:
                    f = np.asarray(feather(sc.mask(LCORR_KEEP, dil=3), 6.0), np.float32)
                    d = d * (1 - f.reshape(f.shape[0], f.shape[1], 1))
                x = x + d
            elif op.startswith('lcorr'):
                x = self.luma_corr(x, stem, op[5], float(op[6:]))
            elif op.startswith('adablur'):
                x = self.adaptive_blur(x, stem, float(op[7:] or 1.0))
            elif op.startswith('blur'):
                x = np.asarray(Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(float(op[4:]))), np.float32)
            elif op.startswith('noise'):
                x = x + np.random.default_rng(zlib.crc32(stem.encode())).normal(0, float(op[5:]), x.shape)
            elif op.startswith('jpeg'):
                x = jpeg(np.clip(x, 0, 255), int(op[4:]))
            elif op.startswith('lq'):
                # luma steps of k grey levels: every channel of a pixel moves by the same amount, so the colour
                # histograms stay smooth while flat areas become flat in grey, as in the camera photos
                k = float(op[2:])
                lum = x @ np.array([0.299, 0.587, 0.114], np.float32)
                x = np.round(x + (np.round(lum / k) * k - lum)[..., None])
            elif op.startswith('tnz'):
                # fine luma grain only where the grey image is not flat (3x3 std above t): camera noise on
                # gradients and edges, flat areas stay flat
                a, t = (float(u) for u in op[3:].split('_'))
                lum = (x @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)
                var = uniform_filter(lum * lum, 3) - uniform_filter(lum, 3) ** 2
                key = (stem, a, lum.shape)
                if getattr(self, '_grain', (None,))[0] != key:   # one grain pattern per scene
                    self._grain = (key, np.random.default_rng(zlib.crc32(('tnz' + stem).encode())).normal(
                        0, a, lum.shape).astype(np.float32))
                x = np.round(x + np.where(var > t * t, self._grain[1], 0)[..., None])
            elif op.startswith('sat'):
                m = x.mean(-1, keepdims=True)
                x = m + float(op[3:]) * (x - m)
            elif op.startswith('ds'):
                k = float(op[2:])
                p = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
                x = np.asarray(p.resize((int(w / k), int(h / k)), Image.BICUBIC).resize((w, h), Image.BICUBIC),
                               np.float32)
            else:
                raise ValueError(op)
        return np.clip(x, 0, 255)

    @staticmethod
    def gray_contrast(img):
        """Mean squared grey-level difference of horizontal pixel pairs at distances 1-3 (the GLCM contrast)."""
        if isinstance(img, np.ndarray):   # uint8 RGB array: PIL's own grey conversion, in integers
            a = img.astype(np.int32)
            g = (a[..., 0] * 19595 + a[..., 1] * 38470 + a[..., 2] * 7471 + 0x8000) >> 16
        else:
            g = np.asarray(img.convert('L'), np.int32)
        return float(np.mean([float(((g[:, d:] - g[:, :-d]) ** 2).sum(dtype=np.int64)) / (g.shape[0] * (g.shape[1] - d))
                              for d in (1, 2, 3)]))

    def adaptive_blur(self, x, stem, scale=1.0):
        """Blur until the fine-scale contrast matches the camera's typical contrast (mean over the public real
        photos, the scene's own photo left out): a sharp render gets more blur, a soft one less."""
        g = self.gain
        vals = [c for s_, c in zip(g['stems'], g['contrast']) if s_ != stem]
        target = scale * float(np.mean(vals))
        p = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
        lo, hi = 0.3, 4.0
        if self.gray_contrast(p.filter(ImageFilter.GaussianBlur(lo))) <= target:
            hi = lo
        for _ in range(7):   # contrast falls monotonically with the blur radius
            mid = 0.5 * (lo + hi)
            if self.gray_contrast(p.filter(ImageFilter.GaussianBlur(mid))) > target:
                lo = mid
            else:
                hi = mid
        return np.asarray(p.filter(ImageFilter.GaussianBlur(hi)), np.float32)

    def dual_base(self, sim, stem, sc=None):
        """Both base appearances: their common first operations once, then the two remaining chains at the
        same time (the same computation as building each base on its own)."""
        a, b = list(self.ops), list(self.tone_ops)
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        if self.unclip_primary or self.unclip_tone:
            # base_ops clips at its end, so a shared prefix computed once is clipped before the rest of each chain;
            # a chain marked unclipped is computed in one pass instead
            x = self.base_ops(sim.astype(np.float32), a[:k], stem, sc)
            ft = (self.pool.submit(self.base_ops, sim.astype(np.float32), b, stem, sc) if self.unclip_tone
                  else self.pool.submit(self.base_ops, x.copy(), b[k:], stem, sc))
            pa = (self.base_ops(sim.astype(np.float32), a, stem, sc) if self.unclip_primary
                  else self.base_ops(x, a[k:], stem, sc))
            return pa, ft.result()
        x = self.base_ops(sim.astype(np.float32), a[:k], stem, sc)
        fut = self.pool.submit(self.base_ops, x.copy(), b[k:], stem, sc)
        return self.base_ops(x, a[k:], stem, sc), fut.result()

    def base(self, sim, stem, sc=None):
        if self.ops:
            return self.base_ops(sim.astype(np.float32), self.ops, stem, sc)
        x = np.stack([self.luts[c][sim[..., c].astype(np.int64)] for c in range(3)], -1)
        p = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(self.deg['blur']))
        rng = np.random.default_rng(zlib.crc32(stem.encode()))
        x = np.asarray(p, np.float32) + rng.normal(0, self.deg['noise'], x.shape)
        return jpeg(np.clip(x, 0, 255), self.deg['jpeg'])

    def contexts(self, label, sc):
        """Context keys per scored feature, richest first (same keys as build_prior.py)."""
        pm = sc.mask(['driver_phone'])
        pose = 'none' if not pm.any() else ('ear' if np.nonzero(pm)[0].mean() / pm.shape[0] < 0.7 else 'lap')
        out = {}
        for k, v in scored_features(label).items():
            ks = [f'{k}={v}']
            if k == 'driver_phone' and v == 'YES':
                ks.insert(0, f'{k}={v}|{pose}')
            if k == 'driver_safety_belt' and v == 'YES':
                ks.insert(0, f'{k}={v}|{label.get("driver_tshirt_color")}')
            out[k] = ks
        return out

    def table(self, stem):
        if not (self.loo and stem in self.prior_by_stem):
            return self.prior, self.frag, self.agree
        t = {k: dict(v) for k, v in self.prior.items()}
        for row in self.prior_by_stem[stem]:
            t[row[0]][row[1]] -= row[2] if len(row) > 2 else 1
        f = {k: list(v) for k, v in self.frag.items()}
        for key, flip in self.frag_by_stem.get(stem, []):
            f[key][0] -= flip
            f[key][1] -= 1
        g = {k: {a: list(v) for a, v in d.items()} for k, d in self.agree.items()}
        for key, a, w, ag in self.agree_by_stem.get(stem, []):
            g[key][a][0] -= w
            g[key][a][1] -= ag
        return t, f, g

    def same_probs(self, ctxs, tables, answers, alpha=0.5):
        """Per scored feature, P(the system gives the real photo the same answer as this image), from
        public statistics: the answer distribution of the real photos in the same context (optionally
        the conditional agreement rate), floored by the context's hardware fragility (a real-photo answer
        that flips across numeric setups of the system)."""
        table, frag, agree = tables
        out = []
        for k, keys in ctxs.items():
            a = str(norm(answers.get(k)))
            cnt = {}
            for key in keys:
                cnt = table.get(key, {})
                if sum(cnt.values()) >= self.min_support - 1e-9:
                    break
            q = (cnt.get(a, 0) + alpha / 4) / (sum(cnt.values()) + alpha)
            if agree and self.use_agree:
                sup, ag = 0.0, 0.0
                for key in keys:
                    sup, ag = agree.get(key, {}).get(a, [0.0, 0.0])
                    if sup >= self.min_support - 1e-9:
                        break
                q = (ag + q) / (sup + 1.0)   # agreement rate shrunk towards the marginal
            if self.use_frag:
                f, n = 0.0, 0.0
                for key in keys:
                    f, n = frag.get(key, [0.0, 0.0])
                    if n >= self.min_support - 1e-9:
                        break
                phi = f / (n + 1) if n > 0 else 0.0
                q = 1 - (1 - q) * (1 - phi)
            out.append(q)
        return out

    def feature_q(self, ctxs, tables, answers):
        """Per scored feature, the probability that it does not fail. 'differ': P(same answer as the real photo).
        'label': the label is known, so whether this image's answer is wrong is known; a wrong answer fails
        when the real photo's answer is right, P = rho from the same public statistics (no fragility floor,
        which would raise rho)."""
        if self.fail_rule != 'label':
            return self.same_probs(ctxs, tables, answers)
        uf, self.use_frag = self.use_frag, False
        try:
            rho = self.same_probs(ctxs, tables, self._truth)
        finally:
            self.use_frag = uf
        return [1.0 if str(norm(answers.get(k))) == self._truth.get(k) else 1.0 - r for k, r in zip(ctxs, rho)]

    def default_rate(self, stem):
        """Share of public real photos answered NO / UNKNOWN on every scored feature (the scene's own photo
        left out)."""
        if not self.default_mode or not self.default_by_stem:
            return 0.0
        d = {s: v for s, v in self.default_by_stem.items() if s != stem}
        return sum(d.values()) / max(len(d), 1)

    def scores(self, ctxs, tables, answers):
        """(robust, p_fail): p_fail = 1 - prod q; robust = the same without the single most decisive
        feature, i.e. the failure must not hinge on one feature whose real-photo answer could be atypical."""
        if not answers:
            return (-1.0, -1.0, 0.0, 0)
        qs = self.feature_q(ctxs, tables, answers)
        # groups: independent feature groups whose answer most likely differs from the real photo's
        groups = len({feature_group(k) for k, v in zip(ctxs, qs) if v < self.group_q})
        q = sorted(qs)
        pm = float(np.prod(q)) if q else 1.0
        flips = float(np.mean([1 - v for v in q])) if q else 0.0
        pr = pm / q[0] if q and q[0] > 0 else pm
        if self._pi > 0 and self.fail_rule != 'label':   # mixture: with probability pi the real photo gets the all-NO / UNKNOWN answer
            if all(str(norm(answers.get(k))) in ('NO', 'UNKNOWN') for k in ctxs):
                pm, pr = self._pi + (1 - self._pi) * pm, self._pi + (1 - self._pi) * pr
            else:
                pm, pr = (1 - self._pi) * pm, (1 - self._pi) * pr
        return (1 - pr, 1 - pm, flips, groups)

    def p_fail(self, ctxs, tables, answers):
        return self.scores(ctxs, tables, answers)[1]

    @staticmethod
    def present(sc, needs):
        return all(sc.mask(alt.split('|')).any() for alt in needs)

    def compose(self, screened, key, ctxs, table, sc):
        """Composites for the composition stage: the best candidate so far plus one local edit aimed at a
        feature group whose answer does not differ yet from the most likely real-photo answer."""
        best = max(screened, key=lambda n: key(screened[n][0], n))
        limit = self.compose_max
        if self.early_stop and self._composed and '+' not in best:
            if not self.compose_alt or self._alt_done or screened[best][0][1] >= self.compose_alt_p:
                return []   # the previous composition stage did not improve the best candidate
            # a weak pick: compose once more from the best single candidate on the other base
            self._alt_done = True
            other = [n for n in screened if '+' not in n and n.endswith('@t') != best.endswith('@t')]
            if not other:
                return []
            best = max(other, key=lambda n: key(screened[n][0], n))
            limit = self.compose_alt
        self._composed = True
        a = self._ans.get(best)
        if not a:
            return []
        qs = self.feature_q(ctxs, table, a)
        done = {feature_group(k) for k, v in zip(ctxs, qs) if v < self.group_q}
        todo = {feature_group(k) for k in ctxs} - done
        byg = {}
        for g, es in GROUP_EDITS.items():
            if g in todo or g in ('push', 'seat'):   # pushers / upholstery move near-tied answers of any group
                byg[g] = [f'{best}+{e}' for e in es
                          if self.present(sc, CANDIDATES[e][1]) and e not in best.split('+')]
        # interleave the groups so a short list still covers every group
        mix = [v[i] for i in range(max((len(v) for v in byg.values()), default=0)) for v in byg.values() if i < len(v)]
        return mix[:limit]

    def _prepare(self, futs):
        return self.sut.prepare([f.result() for f in futs])

    @staticmethod
    def _yes_margin(a, mg):
        """How close an answer is to a child-seat YES: 99 when answered, else the logit margin of the YES
        alternative at its decision (negative: NO preferred), -99 when the decision was not examined."""
        if a.get('baby_seat') == 'YES':
            return 99.0
        ms = [m for (_d, kind, k, o, m) in (mg or []) if kind == 'value' and k == 'baby_seat' and o == 'YES']
        return float(ms[0]) if ms else -99.0

    def render(self, name, B, sc, shirt, stem):
        parts = name.split('+')
        tone = parts[0].endswith('@t')
        if tone:
            parts[0], B = parts[0][:-2], self._BT
        rng = np.random.default_rng(zlib.crc32((stem + name).encode()))
        x = B
        for p in parts:
            x = CANDIDATES[p][0](np.asarray(x, np.float32), sc, shirt, rng)
        if self.restore and any(p in self.restore for p in parts):
            x = self.restore_contrast(x, B)
        return self.finished(x, stem, tone)

    def restore_contrast(self, x, B):
        """After a softening edit, bring the image's fine-scale contrast back to the base's by sharpening the
        parts the edit left (almost) unchanged, so the camera's overall texture statistics stay the same."""
        memo = getattr(self, '_target', (None, None))
        if memo[0] is not B:   # the base contrast, once per scene
            memo = (B, self.gray_contrast(np.clip(B, 0, 255).astype(np.uint8)))
            self._target = memo
        target = memo[1]
        x = np.clip(x, 0, 255).astype(np.float32)
        if self.gray_contrast(x.astype(np.uint8)) >= target:
            return x
        keep = 1 - feather(np.abs(x - B).mean(-1) > 3, 4.0)
        detail = (x - gaussian_filter(x, (1.5, 1.5, 0))) * keep
        lo, hi = 0.0, 4.0
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            if self.gray_contrast(np.clip(x + mid * detail, 0, 255).astype(np.uint8)) < target:
                lo = mid
            else:
                hi = mid
        return np.clip(x + hi * detail, 0, 255)

    def finished(self, x, stem, tone=False):
        """The returned image: the configured finishing operations (fine texture), then 8-bit."""
        fin = self.finish
        if self.finish_e2 and self._e2 and (self.finish_e2_tone or not tone):
            fin = self.finish_e2   # the exposure-2 photos carry grain in flat areas too
        if fin:
            x = self.base_ops(np.clip(x, 0, 255).astype(np.float32), fin, stem)
        return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))

    @staticmethod
    def regime(label):
        """True for the high exposure-compensation setting (public scenes: 2.0 against 0.0)."""
        try:
            return float(label.get('exposure_compensation') or 0.0) >= 1.0
        except (TypeError, ValueError):
            return False

    def translate(self, image, auxiliary_data=None):
        try:
            return self._translate(image, auxiliary_data)
        except Exception as e:  # never leave a scene untranslated: fall back to the base appearance
            import sys
            print(f'translate fallback ({type(e).__name__}: {e})', file=sys.stderr, flush=True)
            sim = np.asarray(image.convert('RGB'), np.float32)
            stem = str((auxiliary_data or {}).get('stem', ''))
            self._e2 = self.regime((auxiliary_data or {}).get('label') or {})
            return self.finished(self.base(sim, stem), stem)

    def _translate(self, image, auxiliary_data=None):
        aux = auxiliary_data or {}
        sim = np.asarray(image.convert('RGB'), np.float32)
        stem = str(aux.get('stem', ''))
        label = aux.get('label') or {}
        self._e2 = self.regime(label)
        seg = aux.get('segmentation')
        seg = None if seg is None else np.asarray(seg.convert('RGB').resize(image.size, Image.NEAREST))
        sc = Scene(sim, seg, self.classes)
        if self.ops and self.tone_ops:
            B, self._BT = self.dual_base(sim, stem, sc)
        else:
            B = self.base(sim, stem, sc)
            self._BT = self.base_ops(sim.astype(np.float32), self.tone_ops, stem, sc) if self.tone_ops else B
        if self.sut is None or seg is None or not label:
            return self.finished(B, stem)
        shirt = label.get('driver_tshirt_color') or 'BLACK'
        ctxs, table = self.contexts(label, sc), self.table(stem)
        self._truth = {k: ('YES' if v else 'NO') if isinstance(v, bool) else str(norm(v))
                       for k, v in label.items() if k in ctxs}
        if 'baby' in ctxs and label.get('baby') is None:
            self._truth['baby'] = 'UNKNOWN'
        self._pi = self.default_rate(stem)
        self._composed = False
        self._alt_done = False
        started = time.perf_counter()
        elapsed = lambda: time.perf_counter() - started
        stages = self.stages or [self.order]
        gates = [self.stage_gate[i] if i < len(self.stage_gate) else None for i in range(len(stages))]
        bn = lambda n: n[:-2] if n.endswith('@t') else n
        stages = [st if st == ['compose'] else
                  [n for n in st if all(bn(q) in CANDIDATES and self.present(sc, CANDIDATES[bn(q)][1]) for q in n.split('+'))
                   and (self.tone_ops or not n.endswith('@t'))] for st in stages]
        gates = [g for g, st in zip(gates, stages) if st]
        stages = [st for st in stages if st]
        names = [n for st in stages for n in st]
        rank = {n: i for i, n in enumerate(names)}
        cost = {}
        cst = lambda n: sum(self.cost.get(p, self.cost.get(bn(p), 0.0)) for p in n.split('+'))
        if self.util_lam:
            lam_, kap_ = self.util_lam, self.util_kappa
            def key(sc_, n):
                pf = (1 - kap_) * sc_[1] + kap_ * max(sc_[0], 0.0)
                if self.util_cal:
                    pf = min(max(pf, 1e-3), 1 - 1e-3)
                    pf = 1.0 / (1.0 + math.exp(-(self.util_cal[0] * math.log(pf / (1 - pf)) + self.util_cal[1])))
                return (round(math.log(max(pf, 1e-4)) - lam_ * cost.get(n, cst(n)), 4), -rank[n])

            def settled(ci_):
                # no candidate still to be checked can beat the best so far (log P <= 0, known costs)
                if not screened:
                    return False
                bu = max(key(v[0], n)[0] for n, v in screened.items())
                rest = [m for _, ch in chunks[ci_:] for m in ch]
                if not rest:
                    return True
                bnd = []
                for m in rest:
                    if m == 'compose':
                        b0 = max(screened, key=lambda n: key(screened[n][0], n))
                        bnd.append(cst(b0) + min(self.cost.get(e, 0.0) for es in GROUP_EDITS.values() for e in es))
                    else:
                        bnd.append(cst(m))
                return bu >= -lam_ * max(min(bnd), 0.0) - 1e-9   # noise-level negative costs ignored
        elif self.stages:
            # threshold selection: a candidate is eligible when its failure is likely and does not hinge on a
            # single feature; among eligible ones the most realistic wins (lowest realism cost), then the one
            # expected to change the most features. Without an eligible candidate: the most likely failure.
            def key(sc_, n):
                ok = sc_[1] >= self.tau_p and sc_[0] >= self.tau_r and sc_[3] >= self.min_groups
                if ok:
                    return (1, -cost.get(n, 0.0), round(sc_[2] if len(sc_) > 2 else 0.0, 3), sc_[1], -rank[n])
                if self.min_groups:
                    return (0, 0.0, sc_[3], round(sc_[1], 3), round(sc_[0], 3), -cost.get(n, 0.0), -rank[n])
                if self.fallback == 'p':
                    return (0, 0.0, round(sc_[1], 3), sc_[0], -rank[n])
                return (0, 0.0, round(sc_[0], 3), sc_[1], -rank[n])
        elif self.lam or self.alpha:
            util = lambda sc_, n: (0.5 * sc_[0] + 0.5 * sc_[1] + self.alpha * (sc_[2] if len(sc_) > 2 else 0.0)
                                   - self.lam * cost.get(n, 0.0))
            key = lambda sc_, n: (round(util(sc_, n), 3), -rank[n])
        else:
            key = lambda sc_, n: (round(sc_[0], 3), sc_[1], -rank[n])   # robust, then p_fail, then preference
        screened, calls, verified = {}, 0, {}
        nver = 0   # targeted verifications (a leftover single-image chunk is screened exactly, outside this budget)
        # starting answer of the checks: the system's most common real-photo answer in each context (later
        # stages start from the base image's settled answer); fewer passes until the answer settles
        guess0 = dict(scored_features(label))
        for k, cks in ctxs.items():
            for ck in cks:
                cnt = table[0].get(ck, {})
                if sum(cnt.values()) >= self.min_support - 1e-9:
                    guess0[k] = max(sorted(cnt), key=lambda a: cnt[a])
                    break
        self._ans = {}
        self._ym = {}   # per candidate: logit margin of answering YES for the child seat (99: answered YES)
        # 1) screen every candidate (batched calls, an approximation of the check), in preference order
        t_batch = 0.0   # longest batched call so far: never start one that would overrun the budget
        chunks = [(si, st[i:i + self.batch]) for si, st in enumerate(stages) for i in range(0, len(st), self.batch)]
        ahead = {}   # renders of the next chunk, started while the current chunk is being checked
        prep_ahead = {}   # their image preprocessing (the processor's image part), also started ahead
        ci = -1
        for _pass in range(2 if self.resume else 1):
            # a second pass only when screening stopped early on a screened estimate that the exact check
            # then overturned: the verified scores replace the screened ones and screening goes on
            stopped = False
            while ci + 1 < len(chunks):
                ci += 1
                si, chunk = chunks[ci]
                if chunk == ['compose']:
                    if not screened or (not self.util_lam and any(key(v[0], n)[0] == 1 for n, v in screened.items())):
                        continue
                    if self.util_lam and settled(ci + 1) and settled(ci):
                        continue
                    if elapsed() + 1.25 * t_batch > self.time_budget:
                        break
                    chunk = self.compose(screened, key, ctxs, table, sc)
                    if not chunk:
                        continue
                    rank.update({n: len(rank) + i for i, n in enumerate(chunk)})
                    chunks[ci:ci + 1] = [(si, chunk[i:i + self.batch]) for i in range(0, len(chunk), self.batch)]
                    chunk = chunks[ci][1]
                if elapsed() + 1.25 * t_batch > self.time_budget:
                    break
                if self.stages and ci and (self.early_stop or chunks[ci - 1][0] != si) and                     any(key(v[0], n)[0] == 1 for n, v in screened.items()):
                    stopped = True   # a candidate qualified on its screened score
                    break   # a candidate already qualifies (checked in preference order)
                if self.util_lam and ci and settled(ci):
                    stopped = True   # settled on screened scores
                    break
                if self.stages and ci and chunks[ci - 1][0] != si:
                    if gates[si] is not None and screened and max(v[0][0] for v in screened.values()) >= gates[si]:
                        stopped = True   # gated on screened scores
                        break   # this stage is only for failures that still hinge on one feature
                t0 = time.perf_counter()
                futs = ahead.pop(ci, None) or [self.pool.submit(self.render, n, B, sc, shirt, stem) for n in chunk]
                prep_f = prep_ahead.pop(ci, None)
                if self.prefetch and ci + 1 < len(chunks) and chunks[ci + 1][1] != ['compose']:
                    ahead[ci + 1] = [self.pool.submit(self.render, n, B, sc, shirt, stem) for n in chunks[ci + 1][1]]
                    if self.scored and self.proxy_scale >= 1 and hasattr(self.sut, 'prepare'):
                        prep_ahead[ci + 1] = self.prep_pool.submit(self._prepare, ahead[ci + 1])
                imgs = [f.result() for f in futs]
                if self.lam or self.alpha or self.stages:
                    for n, im in zip(chunk, imgs):
                        ps = n.split('+')
                        ck = lambda p: p if p in self.cost else bn(p)   # an '@t' version may carry its own cost
                        if all(ck(p) in self.cost for p in ps):
                            cost[n] = sum(self.cost[ck(p)] for p in ps)
                        else:
                            cost[n] = float(np.abs(np.asarray(im, np.float32)
                                                   - (self._BT if ps[0].endswith('@t') else B)).mean()) / 255.0
                        if ps[0].endswith('@t'):
                            cost[n] -= self.tone_bonus
                if len(imgs) == 1 and self.max_verify and self.single_exact:   # a single image is the exact computation
                    a = self.sut.classify(imgs[0], FEATURE_VALUES)
                    calls += 1
                    verified[chunk[0]] = (self.scores(ctxs, table, a), imgs[0], a)
                    screened[chunk[0]] = (verified[chunk[0]][0], imgs[0])
                    continue
                q = imgs
                if self.proxy_scale < 1:   # screening copies only; the returned image keeps its full size
                    w0, h0 = imgs[0].size
                    q = [im.resize((round(w0 * self.proxy_scale), round(h0 * self.proxy_scale)), Image.BILINEAR)
                         for im in imgs]
                alts = [[] for _ in imgs]
                margs = [[] for _ in imgs]
                if self.scored:
                    prepared = None
                    if prep_f is not None:
                        try:
                            prepared = prep_f.result()
                        except Exception:
                            prepared = None
                    answers = self.sut.classify_batch_scored(q, FEATURE_VALUES, self._ans.get('base') or guess0,
                                                             tie=self.tie, max_alt=self.max_alt, prepared=prepared)
                    alts = getattr(self.sut, 'last_alts', None) or alts
                    margs = getattr(self.sut, 'last_margins', None) or margs
                else:
                    answers = self.sut.classify_batch(imgs, FEATURE_VALUES)
                for n, img, a, al in zip(chunk, imgs, answers, alts):
                    s_ = self.scores(ctxs, table, a)
                    for _m, a2 in al:   # the check may take a near-tied decision the other way: assume the worse
                        s_ = tuple(min(x, y) for x, y in zip(s_, self.scores(ctxs, table, a2)))
                    screened[n] = (s_, img)
                    self._ans[n] = a
                    self._ym[n] = self._yes_margin(a, margs[chunk.index(n)])
                t_batch = max(t_batch, time.perf_counter() - t0)
            for fs in ahead.values():   # renders no longer needed
                for f in fs:
                    f.cancel()
            for f in prep_ahead.values():
                f.cancel()
            ahead, prep_ahead = {}, {}
            # 2) verify the best-ranked candidates with the check's own single-image computation
            order = sorted(screened, key=lambda n: key(screened[n][0], n), reverse=True)
            for j, n in enumerate(order):
                if n not in verified:
                    if nver >= self.max_verify or elapsed() > self.time_budget:
                        break   # on slow hardware the budget can be spent before any verification
                    a = self.sut.classify(screened[n][1], FEATURE_VALUES)
                    calls += 1
                    nver += 1
                    verified[n] = (self.scores(ctxs, table, a), screened[n][1], a)
                best_n = max(verified, key=lambda m: key(verified[m][0], m))
                nxt = order[j + 1] if j + 1 < len(order) else None
                if nxt is None or key(verified[best_n][0], best_n) >= key(screened[nxt][0], nxt):
                    break   # no remaining screened candidate can rank higher
            if not (stopped and verified and ci < len(chunks) and elapsed() + 1.25 * t_batch <= self.time_budget):
                break
            if not any(key(verified[m][0], m) < key(screened[m][0], m) for m in verified):
                break
            for m in verified:
                screened[m] = (verified[m][0], verified[m][1])
            ci -= 1   # the chunk at which screening stopped comes next
        # 3) last resort: an empty child seat and no candidate that fails on an absent object. The SUT can be made to
        #    read a child seat into the rear once the seat is recolored, the rear softened and the luggage stands out,
        #    a narrow route that single edits do not reach. Tints are ranked by how close the SUT comes to a child-seat
        #    YES, the closest are paired with the local blurs, then with luggage recoloring; a verified pick that fails
        #    on the child seat replaces a pick whose failure rests on present objects only.
        if self.fb_seat and self.scored and screened:
            lab = dict(scored_features(label))
            pool_ = verified or screened
            cur = max(pool_, key=lambda m: key(pool_[m][0], m))
            # hedge: also when the pick does not already read a child seat, since its failure may rest on present
            # objects that the scene's real photo itself misreads (then they are not counted)
            cur_a = (pool_[cur][2] if len(pool_[cur]) > 2 else None) or self._ans.get(cur) or {}
            hedge = self.fb_hedge and cur_a.get('baby_seat') != 'YES'
            if lab.get('baby_seat') == 'NO' and (pool_[cur][0][1] < self.fb_p or hedge) and elapsed() < self.fb_budget:
                ok = lambda n: all(q in CANDIDATES for q in n.split('+'))

                def fb_screen(names):
                    names = [n for n in dict.fromkeys(names) if ok(n) and n not in screened]
                    rank.update({n: len(rank) + i for i, n in enumerate(names) if n not in rank})
                    for i_ in range(0, len(names), self.batch):
                        if elapsed() > self.fb_budget:
                            return
                        ch = names[i_:i_ + self.batch]
                        ims = list(self.pool.map(lambda n: self.render(n, B, sc, shirt, stem), ch))
                        ans = self.sut.classify_batch_scored(ims, FEATURE_VALUES, self._ans.get('base') or guess0,
                                                             tie=self.tie, max_alt=self.max_alt)
                        als = getattr(self.sut, 'last_alts', None) or [[] for _ in ims]
                        mgs = getattr(self.sut, 'last_margins', None) or [[] for _ in ims]
                        for n, im, a, al, mg in zip(ch, ims, ans, als, mgs):
                            s_ = self.scores(ctxs, table, a)
                            for _m, a2 in al:
                                s_ = tuple(min(x, y) for x, y in zip(s_, self.scores(ctxs, table, a2)))
                            screened[n] = (s_, im)
                            self._ans[n] = a
                            self._ym[n] = self._yes_margin(a, mg)
                            cost[n] = cst(n)
                        if any(self._ym.get(n) == 99.0 for n in ch):
                            return

                hit = lambda ns: any(self._ym.get(n) == 99.0 for n in ns)
                tints = [t for t in self.fb_tints if ok(t)]
                fb_screen(tints)
                top = sorted([t for t in tints if t in self._ym], key=lambda t: -self._ym[t])[:3]
                if not hit(tints) and top:
                    fb_screen([b_ + '+' + t for t in top for b_ in self.fb_blurs])
                pairs = [b_ + '+' + t for t in top for b_ in self.fb_blurs if b_ + '+' + t in self._ym]
                if not hit(tints + pairs) and top and lab.get('suitcase') == 'YES':
                    trip = []
                    for t in top:
                        ps = [b_ for b_ in self.fb_blurs if b_ + '+' + t in self._ym]
                        if ps:
                            bb = max(ps, key=lambda b_: self._ym[b_ + '+' + t])
                            trip += [b_ + '+' + t + '+' + g for b_ in dict.fromkeys([bb] + self.fb_blurs[:3])
                                     for g in self.fb_luggage]
                    fb_screen(trip)
                cand = sorted([n for n in screened if self._ym.get(n) == 99.0 and n not in verified],
                              key=lambda n: key(screened[n][0], n), reverse=True)[:2]
                for n in cand:   # the exact check decides; the first confirmed child-seat failure is taken
                    a = self.sut.classify(screened[n][1], FEATURE_VALUES)
                    calls += 1
                    verified[n] = (self.scores(ctxs, table, a), screened[n][1], a)
                    if a.get('baby_seat') == 'YES' and verified[n][0][1] >= self.fb_accept:
                        fb_pick = n
                        break
                else:
                    fb_pick = None
                if fb_pick is not None:
                    verified = {fb_pick: verified[fb_pick]}   # the child-seat failure replaces the weaker pick
        if verified:
            best_name = max(verified, key=lambda m: key(verified[m][0], m))
            (best_r, best_p, *_), best, best_ans = verified[best_name]
        elif screened:   # nothing verified within the budget: the best batched estimate
            best_name = max(screened, key=lambda m: key(screened[m][0], m))
            (best_r, best_p, *_), best = screened[best_name]
            best_ans = self._ans.get(best_name, {}) if self.log_path else {}
        else:
            best_name, best_r, best_p, best, best_ans = 'base', -1.0, -1.0, None, {}
        if self.strip_nogain and not verified and best is not None:
            # a last edit that changed neither the screened scores nor the answers adds nothing: return the parent
            # (already rendered, finished and screened in the same kind of batched call)
            while '+' in best_name:
                par = best_name.rsplit('+', 1)[0]
                if (par in screened and screened[par][0] == screened[best_name][0]
                        and self._ans.get(par) == self._ans.get(best_name)):
                    best_name, best = par, screened[par][1]
                else:
                    break
        state = {'calls': calls, 'screened': len(screened)}
        if self.sut is not None:
            state['unsettled'] = getattr(self.sut, 'last_unsettled', 0)
        self.log.append({'stem': stem, 'pick': best_name, 'p_fail': round(best_p, 4), 'robust': round(best_r, 4),
                         'calls': state['calls'], 'unsettled': state.get('unsettled', 0),
                         'screened': state['screened'], 'seconds': round(elapsed(), 1), 'answers': best_ans})
        if self.log_path:
            self.log[-1]['scores'] = {n: [round(v[0][0], 3), round(v[0][1], 3)] for n, v in screened.items()}
        if self.log_path:  # validation runs only
            with open(self.log_path, 'a') as f:
                f.write(json.dumps(self.log[-1]) + chr(10))
        return best if best is not None else self.finished(B, stem)


def create_translator(device='cuda'):
    return Translator(device)
