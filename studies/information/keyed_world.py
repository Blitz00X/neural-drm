"""Keyed hash-grid value-noise world for the practical-impossibility experiment.

The same function family is used for every condition. The session key changes
the hash, not just a phase shift. The player has the key; the analyst does not.
"""

import numpy as np

_U64 = np.uint64
_MASK64 = (1 << 64) - 1
_TWO64 = 18446744073709551616.0


def _mix64(x):
    """splitmix64 finalizer; uint64 wraparound is intentional."""
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> _U64(27))) * _U64(0x94D049BB133111EB)
        x = x ^ (x >> _U64(31))
    return x


def _hash01(ix, iy, key, octave, salt):
    """Hash a grid corner to [0, 1] with a 64-bit key."""
    ix = np.asarray(ix, dtype=np.uint64)
    iy = np.asarray(iy, dtype=np.uint64)
    k = _U64(int(key) & _MASK64)
    with np.errstate(over="ignore"):
        h = ix * _U64(0x9E3779B97F4A7C15)
        h = h ^ (iy * _U64(0xC2B2AE3D27D4EB4F))
        h = h ^ (k * _U64(0x165667B19E3779F9))
        h = h ^ (_U64(octave) * _U64(0x27D4EB2F165667C5))
        h = h ^ _U64(salt)
        h = _mix64(h)
    return h.astype(np.float64) / _TWO64


def _smoothstep(t):
    return t * t * (3.0 - 2.0 * t)


def _value_noise(x, y, key, octaves, base_freq=2.0, salt=1):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    total = np.zeros_like(x, dtype=np.float64)
    amp_sum = 0.0
    amp = 1.0
    for octave in range(octaves):
        freq = base_freq * (2.0 ** octave)
        gx = x * freq
        gy = y * freq
        ix = np.floor(gx).astype(np.int64)
        iy = np.floor(gy).astype(np.int64)
        fx = _smoothstep(gx - ix)
        fy = _smoothstep(gy - iy)
        v00 = _hash01(ix, iy, key, octave, salt)
        v10 = _hash01(ix + 1, iy, key, octave, salt)
        v01 = _hash01(ix, iy + 1, key, octave, salt)
        v11 = _hash01(ix + 1, iy + 1, key, octave, salt)
        v0 = v00 * (1.0 - fx) + v10 * fx
        v1 = v01 * (1.0 - fx) + v11 * fx
        total += amp * (v0 * (1.0 - fy) + v1 * fy)
        amp_sum += amp
        amp *= 0.5
    return total / amp_sum


def _key_params(key):
    """Derive a keyed global affine transform from the session key."""
    h = int(_mix64(np.array([int(key) & _MASK64], dtype=np.uint64))[0])
    u1 = h / _TWO64
    u2 = ((h >> 16) & 0xFFFF) / 65536.0
    u3 = ((h >> 32) & 0xFFFF) / 65536.0
    u4 = ((h >> 48) & 0xFFFF) / 65536.0
    theta = 2.0 * np.pi * u1
    scale = 0.8 + 0.4 * u2
    tx = 0.2 * (u3 - 0.5)
    ty = 0.2 * (u4 - 0.5)
    return theta, scale, tx, ty


def warped_world(x, y, key, octaves=2):
    """Keyed global warp over a smooth public base world.

    The base world is fixed and learnable; the keyed affine warp changes the
    global mapping. With a fixed key the analyst can pool patches and learn the
    warp; with a rotated key each session has a different warp and the previous
    data does not apply.
    """
    theta, scale, tx, ty = _key_params(key)
    c, s = np.cos(theta), np.sin(theta)
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xr = scale * (c * x - s * y) + tx
    yr = scale * (s * x + c * y) + ty
    height = _value_noise(xr, yr, 0xB5E, octaves, salt=3)
    moisture = _value_noise(xr + 0.37, yr + 0.61, 0xB5E, octaves, salt=5)
    biome = (height >= 0.5).astype(np.int64) * 2 + (moisture >= 0.5).astype(np.int64)
    return height, biome


def world(x, y, key, octaves=4):
    """Return (height, biome) for coordinates x, y under a session key.

    height is in [0, 1]; biome is one of {0, 1, 2, 3}.
    """
    height = _value_noise(x, y, key, octaves, salt=1)
    moisture = _value_noise(x, y, key, octaves, salt=2)
    biome = (height >= 0.5).astype(np.int64) * 2 + (moisture >= 0.5).astype(np.int64)
    return height, biome
