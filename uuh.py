#!/usr/bin/env python3
"""
Romantic particle bouquet: blush lilies + roses in pink paper with a satin bow,
falling petals, twinkling pollen, a soft glow, and an iridescent butterfly that
hovers over the flowers leaving a trail of fairy dust.

    pip install pygame numpy
    python bouquet.py                      # live window, ESC to quit
    python bouquet.py --frames out 300     # dump 300 PNG frames (headless)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

if "--frames" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

# ----------------------------------------------------------------- settings
WIDTH, HEIGHT = 720, 1280          # window size (try 1080, 1920)
RENDER_SCALE = 2                   # particles drawn at 1/2 size then smoothly scaled up
FPS = 60
INTRO_SECONDS = 4.0
ZOOM_CYCLE_SECONDS = 24.0
SEED = 11
GLOW = 55                          # 0 = no glow, 255 = very strong

LILY_COUNT, ROSE_COUNT, LEAF_COUNT = 38, 10, 14
LILY_LENGTH = 1.1
PETAL_POINTS = 1000
DOME_RADIUS = 1.75
DOME_LIFT = 0.3
CAMERA_DIST = 12.0
FOCAL = 1392.0 * HEIGHT / 1280 / RENDER_SCALE

BF_SCALE = 0.62
BF_POINTS = 10000
FALLING_PETALS, SPARKLES, TRAIL = 110, 420, 80

TAU = math.tau
f32 = lambda *v: np.array(v, np.float32)
WHITE, CREAM = f32(255, 248, 252), f32(255, 250, 220)
MORPHO_LIGHT = f32(170, 246, 255)
DUST = f32(190, 225, 255)
GOLD, SATIN = f32(255, 214, 150), f32(255, 247, 232)

LILY_PALETTES = [                       # (main pink, deep stripe, edge white)
    (f32(255, 84, 172), f32(232, 10, 108), WHITE),
    (f32(255, 132, 192), f32(238, 72, 142), WHITE),
    (f32(255, 208, 226), f32(242, 142, 186), f32(255, 253, 247)),
]
ROSE_PALETTES = [                       # (inner, outer)
    (f32(210, 25, 90), f32(255, 150, 190)),
    (f32(236, 108, 100), f32(255, 206, 176)),
    (f32(226, 80, 132), f32(255, 202, 222)),
]


# ------------------------------------------------------------------ helpers
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def perp_frame(d, rng):
    a = normalize(np.cross(d, rng.normal(size=3)))
    return a, np.cross(d, a)


def mix(c0, c1, t):
    t = np.asarray(t, np.float32)[:, None]
    return c0 * (1 - t) + c1 * t


def direction(polar, azimuth):
    return np.array([math.sin(polar) * math.cos(azimuth), math.cos(polar),
                     math.sin(polar) * math.sin(azimuth)])


def cone_radius(y):
    t = np.clip((y + 3.3) / 3.3, 0, 1)
    return 0.12 + 1.5 * t ** 1.1


# ------------------------------------------------------------------ flowers
def make_lily(center, d, rng, size, openness, pal):
    pink, deep, white = pal
    a, b = perp_frame(d, rng)
    pts, cols = [], []
    for k in range(6):
        inner = k % 2 == 0
        phi = TAU * k / 6 + rng.normal(0, 0.04)
        l = a * math.cos(phi) + b * math.sin(phi)
        side = np.cross(d, l)
        th0 = (0.25 if inner else 0.5) * openness + rng.normal(0, 0.04)
        curl = (1.3 if inner else 1.9) * openness
        n = PETAL_POINTS
        u, v = rng.random(n), rng.uniform(-1, 1, n)
        th = th0 + curl * u
        cx = (np.sin(th) - math.sin(th0)) / curl
        cy = (math.cos(th0) - np.cos(th)) / curl
        width = (0.27 * np.sin(np.pi * u ** 0.8) ** 0.9 + 0.015) * size
        w = v * width
        normal = -np.outer(np.sin(th), d) + np.outer(np.cos(th), l)
        pos = (center + LILY_LENGTH * size * (np.outer(cx, d) + np.outer(cy, l))
               + np.outer(w, side)
               - normal * (0.35 * np.abs(w) * np.abs(v))[:, None]
               + normal * (0.03 * size * np.sin(16 * u + 3 * k) * np.abs(v))[:, None])
        av = np.abs(v)
        col = mix(pink, white, smoothstep(0.5, 1.0, av) * 0.92)
        stripe = np.exp(-(v / 0.2) ** 2) * smoothstep(0.1, 0.75, u) * 0.8
        col = mix(col, deep, stripe)
        col = mix(col, CREAM, 1 - smoothstep(0.0, 0.3, u))
        col = mix(col, white, smoothstep(0.88, 1.0, u) * 0.45)
        spot = rng.random(n) < 0.12 * smoothstep(0.05, 0.3, u) * (1 - smoothstep(0.5, 0.75, u)) * (1 - av)
        col[spot] = deep * 0.62
        col *= (0.6 + 0.4 * smoothstep(0.0, 0.35, u))[:, None]
        col *= (0.92 + 0.12 * np.sin(5 * u + 2 * v + k))[:, None]      # soft sheen
        pts.append(pos)
        cols.append(col)

    for k in range(6):                                  # stamens
        phi = TAU * k / 6 + 0.5 + rng.normal(0, 0.1)
        l = a * math.cos(phi) + b * math.sin(phi)
        s = np.linspace(0, 1, 36)
        path = center + size * (np.outer(s * LILY_LENGTH * 0.62, d) + np.outer(0.3 * s ** 2, l))
        pts.append(path)
        cols.append(np.tile(f32(246, 238, 205), (len(s), 1)))
        pts.append(path[-1] + rng.normal(0, 0.035 * size, (28, 3)))
        cols.append(mix(f32(150, 70, 30), f32(225, 140, 50), rng.random(28)))
    s = np.linspace(0, 1, 40)
    pts.append(center + size * (np.outer(s * LILY_LENGTH * 0.72, d) + np.outer(0.12 * s ** 2, a)))
    cols.append(np.tile(f32(255, 196, 220), (40, 1)))
    return np.vstack(pts), np.vstack(cols)


def make_rose(center, d, rng, size, pal):
    inner, outer = pal
    a, b = perp_frame(d, rng)
    pts, cols = [], []
    layers = 8
    for i in range(layers):
        m = 260 + i * 60
        r = size * (0.18 + 0.115 * i)
        psi = rng.uniform(0.25, 0.9 + 0.08 * i, m)
        phi = rng.uniform(0, TAU, m)
        rr = r * (1 + 0.1 * np.sin(5 * phi + i * 1.7))
        local = (np.outer(np.sin(psi) * np.cos(phi), a) + np.outer(np.sin(psi) * np.sin(phi), b)
                 + np.outer(np.cos(psi), d))
        pts.append(center + local * rr[:, None])
        base = mix(inner, outer, np.full(m, i / (layers - 1)))
        cols.append(mix(base, WHITE, smoothstep(0.7, 1.4, psi) * 0.35))
    return np.vstack(pts), np.vstack(cols)


def make_leaf(base, d, rng, size):
    a, _ = perp_frame(d, rng)
    n = 500
    u, v = rng.random(n), rng.uniform(-1, 1, n)
    th = 0.3 + 1.6 * u
    cx = (np.sin(th) - math.sin(0.3)) / 1.6
    cy = (math.cos(0.3) - np.cos(th)) / 1.6
    w = v * 0.28 * np.sin(np.pi * u) * size
    pos = base + 1.6 * size * (np.outer(cx, d) + np.outer(cy, np.array([0, -1.0, 0]))) + np.outer(w, a)
    col = mix(f32(46, 128, 92), f32(150, 206, 140), np.exp(-(v / 0.12) ** 2) * 0.7 + rng.random(n) * 0.2)
    return pos, col


def make_wrap(rng, n=55000):
    y = rng.uniform(-3.3, 0.0, n)
    th = rng.uniform(0, TAU, n)
    t = (y + 3.3) / 3.3
    pleat = np.sin(12 * th + 2.5 * np.sin(y))
    r = cone_radius(y) * (1 + 0.07 * pleat)
    shade = 0.65 + 0.35 * (0.5 + 0.5 * pleat)
    col = mix(f32(228, 96, 140), f32(255, 200, 218), t ** 3) * shade[:, None]
    band = (y > -2.0) & (y < -1.8)
    r[band] *= 1.045
    col[band] = mix(GOLD, SATIN, 0.5 + 0.5 * np.sin(th[band] * 9))* shade[band][:, None]
    pos = np.stack([r * np.cos(th), y, r * np.sin(th)], 1)
    return pos, col


def make_bow(rng):
    """Satin bow on the front of the paper cone."""
    pts, cols = [], []
    cy = -1.9
    cz = float(cone_radius(cy)) * 1.08 + 0.05

    def strip(path, wdir, width, n):
        idx = rng.integers(0, len(path), n)
        w = rng.uniform(-1, 1, n)
        p = path[idx] + wdir[idx] * (w * width)[:, None]
        sheen = 0.55 + 0.45 * np.cos(idx / len(path) * TAU * 1.5 + w * 1.3)
        c = mix(GOLD, SATIN, np.clip(0.55 + 0.45 * w * np.cos(idx / len(path) * 7), 0, 1)) * sheen[:, None]
        pts.append(p); cols.append(c)

    for sx in (-1, 1):
        s = np.linspace(0, TAU, 400)
        ex, ey = 0.42 * np.cos(s), 0.26 * np.sin(s)
        rot = sx * 0.28
        x = sx * 0.42 + ex * math.cos(rot) - ey * math.sin(rot)
        yv = 0.05 + ex * math.sin(rot) + ey * math.cos(rot)
        z = 0.07 * np.cos(s) * sx + 0.05 * np.sin(2 * s)
        path = np.stack([x, yv + cy, z + cz], 1)
        radial = np.stack([np.cos(s) * 1.0, np.sin(s), 0 * s], 1)
        strip(path, normalize(radial), 0.1, 3000)
    for sx in (-1, 1):                                      # tails
        t = np.linspace(0, 1, 200)
        yy = cy - 0.05 - 0.95 * t
        xx = sx * (0.06 + 0.3 * t + 0.05 * np.sin(5 * t))
        zz = np.sqrt(np.maximum(cone_radius(yy) ** 2 * 1.1 - xx ** 2, 0.02)) + 0.05
        path = np.stack([xx, yy, zz], 1)
        strip(path, np.tile([1.0, 0, 0], (200, 1)), 0.09, 1100)
    knot = rng.normal(0, 1, (260, 3)) * [0.06, 0.07, 0.04] + [0, cy + 0.05, cz + 0.03]
    pts.append(knot); cols.append(mix(GOLD, SATIN, rng.random(260) * 0.6))
    return np.vstack(pts), np.vstack(cols)


def build_bouquet(rng):
    pts, cols = [], []
    golden = math.pi * (3 - math.sqrt(5))
    max_polar = math.radians(95)
    LIFT = np.array([0.0, DOME_LIFT, 0.0])

    def dome(i, count, polar_max, jitter):
        polar = math.acos(1 - (1 - math.cos(polar_max)) * (i + 0.5) / count)
        return normalize(direction(polar, i * golden) + rng.normal(0, jitter, 3))

    for i in range(LILY_COUNT):
        d = dome(i, LILY_COUNT, max_polar, 0.12)
        pal = LILY_PALETTES[rng.choice(3, p=[0.5, 0.32, 0.18])]
        p, c = make_lily(d * DOME_RADIUS + LIFT, d, rng, rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.1), pal)
        pts.append(p); cols.append(c)
    for i in range(ROSE_COUNT):
        d = dome(i + 0.5, ROSE_COUNT, math.radians(70), 0.05)
        p, c = make_rose(d * (DOME_RADIUS + 0.1) + LIFT, d, rng, 0.45, ROSE_PALETTES[i % 3])
        pts.append(p); cols.append(c)
    for i in range(LEAF_COUNT):
        az = TAU * i / LEAF_COUNT + rng.normal(0, 0.1)
        d = normalize(np.array([math.cos(az), 0.35, math.sin(az)]))
        p, c = make_leaf(np.array([math.cos(az), 0.1, math.sin(az)]) * 1.4, d, rng, 1.0)
        pts.append(p); cols.append(c)
    core = normalize(rng.normal(size=(7000, 3))) * (DOME_RADIUS - 0.25)
    core = core[core[:, 1] > -0.9] + LIFT
    pts.append(core)
    cols.append(mix(f32(200, 50, 120), f32(245, 110, 165), rng.random(len(core))))
    for fn in (make_wrap, make_bow):
        p, c = fn(rng)
        pts.append(p); cols.append(c)
    return np.vstack(pts).astype(np.float32), np.vstack(cols).astype(np.float32)


# ---------------------------------------------------------------- butterfly
class Butterfly:
    def __init__(self, rng):
        def ellipse(cx, cz, ax, az, rot, m):
            r = np.sqrt(rng.random(m)); t = rng.random(m) * TAU
            x, z = r * np.cos(t) * ax, r * np.sin(t) * az
            c, s = math.cos(rot), math.sin(rot)
            return cx + x * c - z * s, cz + x * s + z * c, r

        m = BF_POINTS // 4
        fx, fz, fr = ellipse(0.62, 0.34, 0.62, 0.42, 0.5, m * 3)
        hx, hz, hr = ellipse(0.42, -0.36, 0.40, 0.36, -0.4, m * 2)
        x = np.concatenate([fx, hx, fx, hx]); z = np.concatenate([fz, hz, fz, hz])
        r = np.concatenate([fr, hr, fr, hr])
        n = len(x)
        self.side = np.concatenate([np.ones(n // 2), -np.ones(n // 2)]).astype(np.float32)
        self.wx, self.wz = x.astype(np.float32), z.astype(np.float32)
        ang = np.arctan2(z, x + 1e-3)
        col = mix(f32(20, 80, 235), f32(60, 205, 255), smoothstep(0.0, 1.2, x))
        col[np.abs(np.sin(14 * ang)) > 0.93] *= 0.6
        border = r > 0.86
        col[border] = (12, 24, 80)
        col[(r > 0.93) & (rng.random(n) < 0.28)] = (255, 255, 255)
        glow = (r > 0.55) & (r < 0.8) & (rng.random(n) < 0.05)
        col[glow] = (255, 236, 190)                       # tiny golden flecks
        self.base = col
        self.shimmer_mask = (~border).astype(np.float32)
        bz = rng.uniform(-0.55, 0.3, 400)
        body = np.stack([rng.normal(0, 0.04, 400), rng.normal(0, 0.04, 400), bz], 1)
        head = np.array([0, 0.02, 0.38]) + rng.normal(0, 0.05, (60, 3))
        s = np.linspace(0, 1, 30)[:, None]
        ant = [np.array([0, 0.03, 0.38]) + s * np.array([sx * 0.22, 0.1, 0.42]) for sx in (-1, 1)]
        self.fixed = np.vstack([body, head] + ant).astype(np.float32)
        self.fixed_col = np.tile(f32(22, 26, 46), (len(self.fixed), 1))
        self.count = n + len(self.fixed)

    @staticmethod
    def path(t, k):
        rr = (1.7 - 0.9 * k) * (0.55 + 0.45 * math.sin(0.4 * t) ** 2)
        a = 0.5 * t
        return np.array([rr * math.cos(a),
                         3.05 + 0.25 * math.sin(2.1 * t) + 0.15 * math.sin(0.7 * t),
                         rr * math.sin(a) * 0.7 + 0.5])

    def points(self, t, k):
        pos = self.path(t, k)
        vel = self.path(t + 0.03, k) - pos
        yaw = math.atan2(vel[0], vel[2])
        phase = TAU * (2.7 * t - 1.0 * math.cos(0.5 * t))      # graceful, slightly varying flap
        flap = 0.5 + 0.55 * math.sin(phase)
        sf, cf = math.sin(flap), math.cos(flap)
        wx = self.side * self.wx * cf
        wy = self.wx * sf * (1 + 0.12 * self.wx)
        wz = self.wz - 0.1 * self.wx * sf
        local = np.concatenate([np.stack([wx, wy, wz], 1), self.fixed])
        pitch = -0.3 + 0.1 * math.sin(1.3 * t)
        cp, sp = math.cos(pitch), math.sin(pitch)
        local = np.stack([local[:, 0], local[:, 1] * cp - local[:, 2] * sp,
                          local[:, 1] * sp + local[:, 2] * cp], 1)
        cy, sy = math.cos(yaw), math.sin(yaw)
        world = np.stack([local[:, 0] * cy + local[:, 2] * sy, local[:, 1],
                          -local[:, 0] * sy + local[:, 2] * cy], 1) * BF_SCALE + pos
        shimmer = 0.5 + 0.5 * np.sin(3.0 * t + 5.0 * self.wx + 2.0 * self.wz + 3 * flap)
        wing_col = mix(self.base, MORPHO_LIGHT, shimmer * 0.5 * self.shimmer_mask)
        return world.astype(np.float32), np.vstack([wing_col, self.fixed_col]).astype(np.float32)


# ------------------------------------------------- falling petals, pollen, dust
class Ambient:
    def __init__(self, rng):
        n = FALLING_PETALS
        self.p0 = np.stack([rng.uniform(-3.2, 3.2, n), rng.uniform(0, 9, n), rng.uniform(-2.5, 3.0, n)], 1)
        self.fall = rng.uniform(0.25, 0.5, n)
        self.ph = rng.uniform(0, TAU, n)
        self.spin = rng.uniform(1, 3, n) * rng.choice([-1, 1], n)
        self.tilt = rng.uniform(0.3, 1.2, n)
        r, a = np.sqrt(rng.random(45)), rng.random(45) * TAU
        self.base = np.stack([0.11 * r * np.cos(a), 0 * r, 0.065 * r * np.sin(a)], 1).astype(np.float32)
        pc = mix(f32(255, 150, 190), f32(255, 225, 235), rng.random(n))
        self.pcol = np.repeat(pc[:, None, :], len(self.base), 1)
        m = SPARKLES
        self.sp0 = np.stack([rng.uniform(-3.4, 3.4, m), rng.uniform(-3.5, 4.5, m), rng.uniform(-2.5, 3.5, m)], 1)
        self.sph = rng.uniform(0, TAU, m)
        self.sfreq = rng.uniform(0.8, 2.2, m)
        self.scol = mix(f32(255, 226, 170), f32(255, 255, 255), rng.random(m))
        self.tr_rand = rng.random(TRAIL)
        self.tr_off = rng.normal(0, 1, (TRAIL, 3))

    def points(self, t, k):
        if t < INTRO_SECONDS - 0.3:
            return None
        fade = float(smoothstep(INTRO_SECONDS - 0.3, INTRO_SECONDS + 2.0, t))
        pos = self.p0.copy()
        pos[:, 1] = ((self.p0[:, 1] - self.fall * t) % 9.0) - 4.0
        pos[:, 0] += 0.35 * np.sin(0.8 * t + self.ph)
        pos[:, 2] += 0.3 * np.cos(0.6 * t + self.ph)
        sc = fade * (1 - smoothstep(4.0, 5.0, pos[:, 1])) * smoothstep(-4.0, -3.4, pos[:, 1])
        a = (self.spin * t + self.ph)[:, None]
        bx, bz = self.base[None, :, 0], self.base[None, :, 2]
        x, z = bx * np.cos(a) - bz * np.sin(a), bx * np.sin(a) + bz * np.cos(a)
        b = (self.tilt + 0.3 * np.sin(t + self.ph))[:, None]
        pet = np.stack([x, -z * np.sin(b), z * np.cos(b)], -1) * 1.5
        pet = pet * sc[:, None, None] + pos[:, None, :]
        keep = sc > 0.05
        P = [pet[keep].reshape(-1, 3)]
        C = [self.pcol[keep].reshape(-1, 3)]

        tw = np.clip(np.sin(t * self.sfreq + self.sph), 0, 1) ** 4
        sp = self.sp0 + 0.25 * np.stack([np.sin(0.3 * t + self.sph), np.cos(0.25 * t + self.sph * 2),
                                         np.sin(0.2 * t + self.sph * 3)], 1)
        on = tw > 0.2
        P.append(sp[on]); C.append(self.scol[on] * (0.5 + 0.5 * tw[on])[:, None])

        j = np.arange(TRAIL)                           # fairy dust behind the butterfly
        fall = j / TRAIL
        keep_t = self.tr_rand < (1 - fall) ** 1.2
        tp = np.array([Butterfly.path(t - 0.035 * jj, k) for jj in j[keep_t]])
        tp = tp + self.tr_off[keep_t] * (0.02 + 0.05 * fall[keep_t])[:, None] + [0, -0.12, 0] * fall[keep_t][:, None]
        P.append(tp); C.append(mix(f32(235, 250, 255), f32(70, 150, 255), fall[keep_t]))
        return np.vstack(P).astype(np.float32), np.vstack(C).astype(np.float32)


# ------------------------------------------------------------------- scene
class Scene:
    def __init__(self):
        rng = np.random.default_rng(SEED)
        self.target, self.color = build_bouquet(rng)
        n = len(self.target)
        sphere = normalize(rng.normal(size=(n, 3)))
        self.start = (self.target * 0.3 + sphere * rng.uniform(6, 14, (n, 1))).astype(np.float32)
        h = (self.target[:, 1] - self.target[:, 1].min()) / np.ptp(self.target[:, 1])
        self.delay = (0.5 * h + 0.1 * rng.random(n)).astype(np.float32)
        perm = rng.permutation(n)            # random order so a prefix is a uniform subsample (LOD)
        self.target, self.color = self.target[perm], self.color[perm]
        self.start, self.delay = self.start[perm], self.delay[perm]
        self.butterfly = Butterfly(rng)
        self.ambient = Ambient(rng)
        self.bf_start = (rng.normal(0, 1, (self.butterfly.count, 3)) * 5 + [-6, 3, 2]).astype(np.float32)
        self.bf_delay = rng.uniform(0.3, 0.55, self.butterfly.count).astype(np.float32)
        self.rw, self.rh = WIDTH // RENDER_SCALE, HEIGHT // RENDER_SCALE
        self.buf = np.zeros((self.rw, self.rh, 3), np.uint8)
        self.small = pygame.Surface((self.rw, self.rh))
        xs, ys = np.arange(self.rw)[:, None], np.arange(self.rh)[None, :]
        d = np.sqrt(((xs - self.rw / 2) / self.rw) ** 2 + ((ys - self.rh * 0.42) / self.rh) ** 2 * 0.8)
        g = smoothstep(0.0, 0.62, d)[..., None]
        self.bg = (f32(52, 16, 56) * (1 - g) + f32(5, 3, 12) * g).astype(np.uint8)   # plum glow -> night

    def camera(self, t):
        ph = 0.5 - 0.5 * math.cos(TAU * max(0.0, t - INTRO_SECONDS) / ZOOM_CYCLE_SECONDS)
        k = float(smoothstep(0.1, 0.9, ph))
        return k, 1 + 1.0 * k, -0.2 + 2.3 * k

    def render(self, t):
        k, zoom, ty = self.camera(t)
        lod = int(len(self.target) * (0.6 + 0.4 * float(smoothstep(1.0, 2.0, zoom))))
        target, color = self.target[:lod], self.color[:lod]
        if t < INTRO_SECONDS:
            e = smoothstep(0.0, 1.0, (t / INTRO_SECONDS - self.delay[:lod]) / 0.45).astype(np.float32)
            pos = self.start[:lod] * (1 - e[:, None]) + target * e[:, None]
            ang = (1 - e) * 2.5
            c, s = np.cos(ang), np.sin(ang)
            pos = np.stack([pos[:, 0] * c - pos[:, 2] * s, pos[:, 1], pos[:, 0] * s + pos[:, 2] * c], 1)
            col = color * e[:, None] + DUST * (1 - e)[:, None] * 0.5
        else:
            pos, col = target, color
        yaw, tilt = 0.25 * t, 0.05 * math.sin(0.5 * t)
        cy, sy, ct, st = math.cos(yaw), math.sin(yaw), math.cos(tilt), math.sin(tilt)
        x = pos[:, 0] * cy + pos[:, 2] * sy
        z0 = -pos[:, 0] * sy + pos[:, 2] * cy
        bq = np.stack([x, pos[:, 1] * ct - z0 * st, pos[:, 1] * st + z0 * ct], 1)

        bp, bc = self.butterfly.points(t, k)
        if t < INTRO_SECONDS:
            eb = smoothstep(0.0, 1.0, (t / INTRO_SECONDS - self.bf_delay) / 0.45).astype(np.float32)
            bp = self.bf_start * (1 - eb[:, None]) + bp * eb[:, None]
            bc = bc * eb[:, None] + DUST * (1 - eb)[:, None] * 0.5

        Ps, Cs = [bq, bp], [col, bc]
        amb = self.ambient.points(t, k)
        if amb is not None:
            Ps.append(amb[0]); Cs.append(amb[1])
        P, C = np.vstack(Ps), np.vstack(Cs)

        s = FOCAL * zoom / (CAMERA_DIST - P[:, 2])
        sx = (self.rw / 2 + P[:, 0] * s).astype(np.int32)
        sy_ = (self.rh / 2 - (P[:, 1] - ty) * s).astype(np.int32)
        size = 2 + int(zoom > 1.45)
        m = size + 1
        ok = (sx > m) & (sx < self.rw - m) & (sy_ > m) & (sy_ < self.rh - m)
        idx = np.nonzero(ok)[0]
        zi = P[idx, 2]
        idx = idx[np.argsort(((zi + 6) * 400).astype(np.int16), kind="stable")]   # fast radix sort, far -> near
        shade = 0.72 + 0.28 * smoothstep(-3.0, 3.0, P[idx, 2])
        px = np.clip(C[idx] * shade[:, None], 0, 255).astype(np.uint8)
        flat = (sx[idx] - size // 2) * self.rh + (sy_[idx] - size // 2)

        self.buf[:] = self.bg
        buf3 = self.buf.reshape(-1, 3)
        for dx in range(size):
            for dy in range(size):
                buf3[flat + (dx * self.rh + dy)] = px
        return self.buf

    def present(self, screen, t):
        pygame.surfarray.blit_array(self.small, self.render(t))
        if GLOW:
            g = pygame.transform.smoothscale(self.small, (self.rw // 6, self.rh // 6))
            g = pygame.transform.smoothscale(g, (self.rw, self.rh))
            g.fill((GLOW,) * 3, special_flags=pygame.BLEND_RGB_MULT)
            self.small.blit(g, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        pygame.transform.smoothscale(self.small, (WIDTH, HEIGHT), screen)


# -------------------------------------------------------------------- main
def main():
    pygame.init()
    dump = None
    if "--frames" in sys.argv:
        i = sys.argv.index("--frames")
        dump = (sys.argv[i + 1], int(sys.argv[i + 2]))
        os.makedirs(dump[0], exist_ok=True)
    screen = pygame.display.set_mode((WIDTH, HEIGHT), 0 if dump else pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("bouquet")
    scene = Scene()

    if dump:
        for f in range(dump[1]):
            scene.present(screen, f / 30)
            pygame.image.save(screen, os.path.join(dump[0], f"f{f:04d}.png"))
        return

    clock = pygame.time.Clock()
    t, running = 0.0, True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
        scene.present(screen, t)
        pygame.display.flip()
        t += min(clock.tick(FPS) / 1000.0, 0.05)
    pygame.quit()


if __name__ == "__main__":
    main()