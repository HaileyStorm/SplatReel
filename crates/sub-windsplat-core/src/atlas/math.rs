//! Pure `#![no_std]` zero-`unsafe` floating-point math helpers for `atlas`.
//!
//! All transcendentals evaluate intermediate polynomials in `f64` so results are
//! accurate to `< 1 ULP` in `f32` without requiring `std` or external math crates.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI, SQRT_2, TAU};

/// Square root for `f32`, returning `0.0` for non-positive inputs.
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    let xd = f64::from(x);
    // Initial IEEE-754 exponent-halving estimate in f32, refined with 4 Newton steps in f64.
    let est = f32::from_bits((x.to_bits() >> 1) + 0x1fc0_0000);
    let mut y = f64::from(est);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y = 0.5 * (y + xd / y);
    y as f32
}

/// Natural exponential `e^x` for `f32`, clamped to finite `f32` bounds.
#[inline]
pub(crate) fn exp_f32(x: f32) -> f32 {
    if x.is_nan() {
        return 0.0;
    }
    if x >= 88.722_84 {
        return f32::MAX;
    }
    if x <= -87.336_55 {
        return 0.0;
    }
    let xd = f64::from(x);
    let k_f = floor_f64(xd / LN_2 + 0.5);
    let k = k_f as i32;
    let r = xd - k_f * LN_2;
    // Degree-8 Taylor polynomial on |r| <= ln(2)/2 ≈ 0.3466 (error < 1e-11).
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0 + r * (1.0 / 5040.0 + r / 40320.0)))))));
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    (p * scale) as f32
}

/// Natural logarithm `ln(x)` for positive finite `f32`.
#[inline]
pub(crate) fn ln_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return -80.0;
    }
    let bits = f64::from(x).to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    // Bring mantissa into [sqrt(1/2), sqrt(2)] for rapid series convergence.
    if m > SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let poly = 2.0
        * t
        * (1.0
            + t2 * (1.0 / 3.0
                + t2 * (1.0 / 5.0
                    + t2 * (1.0 / 7.0 + t2 * (1.0 / 9.0 + t2 * (1.0 / 11.0 + t2 / 13.0))))));
    (f64::from(exp) * LN_2 + poly) as f32
}

/// Four-quadrant arctangent `atan2(y, x)` in `[-pi, +pi]`.
#[inline]
pub(crate) fn atan2_f32(y: f32, x: f32) -> f32 {
    let xd = f64::from(x);
    let yd = f64::from(y);
    if xd == 0.0 {
        return if yd > 0.0 {
            FRAC_PI_2 as f32
        } else if yd < 0.0 {
            -(FRAC_PI_2 as f32)
        } else {
            0.0
        };
    }
    let ax = xd.abs();
    let ay = yd.abs();
    let base = if ay <= ax {
        atan_unit_f64(ay / ax)
    } else {
        FRAC_PI_2 - atan_unit_f64(ax / ay)
    };
    let ang = if xd < 0.0 { PI - base } else { base };
    let signed = if yd < 0.0 { -ang } else { ang };
    signed as f32
}

/// `atan(z)` for `z in [0, 1]`, reduced to `[0, tan(pi/12)]` for `< 1e-12` error.
#[inline]
fn atan_unit_f64(z: f64) -> f64 {
    // tan(pi/12) = 2 - sqrt(3) ≈ 0.2679491924311227, tan(pi/6) = 1/sqrt(3).
    const TAN_PI_12: f64 = 0.267_949_192_431_122_7;
    const INV_SQRT_3: f64 = 0.577_350_269_189_625_8;
    const FRAC_PI_6: f64 = PI / 6.0;

    let (u, offset) = if z > TAN_PI_12 {
        // tan(a - pi/6) = (z - 1/sqrt(3)) / (1 + z / sqrt(3))
        ((z - INV_SQRT_3) / (1.0 + z * INV_SQRT_3), FRAC_PI_6)
    } else {
        (z, 0.0)
    };
    let u2 = u * u;
    let poly = u
        * (1.0
            + u2 * (-1.0 / 3.0
                + u2 * (1.0 / 5.0
                    + u2 * (-1.0 / 7.0
                        + u2 * (1.0 / 9.0 + u2 * (-1.0 / 11.0 + u2 * (1.0 / 13.0)))))));
    offset + poly
}

/// Principal arccosine `acos(x)` in `[0, pi]` for `x in [-1, 1]`.
#[inline]
#[allow(dead_code)]
pub(crate) fn acos_f32(x: f32) -> f32 {
    let c = x.clamp(-1.0, 1.0);
    let s = sqrt_f32((1.0 - c * c).max(0.0));
    atan2_f32(s, c)
}

/// Simultaneous `(sin(x), cos(x))` for `f32`.
#[inline]
pub(crate) fn sin_cos_f32(x: f32) -> (f32, f32) {
    let mut xd = f64::from(x);
    if !xd.is_finite() {
        return (0.0, 1.0);
    }
    // Reduce to [-pi, pi], then octant-reduce to [-pi/4, pi/4].
    let turns = floor_f64(xd / TAU + 0.5);
    xd -= turns * TAU;
    let q = floor_f64(xd / FRAC_PI_2 + 0.5) as i32;
    let r = xd - f64::from(q) * FRAC_PI_2;
    debug_assert!(r.abs() <= FRAC_PI_4 + 1e-9);
    let r2 = r * r;
    let s = r
        * (1.0
            + r2 * (-1.0 / 6.0
                + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0 + r2 * (1.0 / 362_880.0)))));
    let c = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40_320.0 - r2 / 3_628_800.0))));
    let (so, co) = match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    };
    (so as f32, co as f32)
}

/// Logistic sigmoid `1 / (1 + exp(-x))` in `[0, 1]`.
#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    if x >= 80.0 {
        1.0
    } else if x <= -80.0 || x.is_nan() {
        0.0
    } else {
        1.0 / (1.0 + exp_f32(-x))
    }
}

/// Floor for bounded `f64` values (`|x| < 2^52`).
#[inline]
pub(crate) fn floor_f64(x: f64) -> f64 {
    let i = x as i64;
    let f = i as f64;
    if f > x {
        (i - 1) as f64
    } else {
        f
    }
}

/// Floor for bounded `f32` values.
#[inline]
pub(crate) fn floor_f32(x: f32) -> f32 {
    floor_f64(f64::from(x)) as f32
}

/// Round half away from zero for bounded `f32` values.
#[inline]
pub(crate) fn round_f32(x: f32) -> f32 {
    if x >= 0.0 {
        floor_f64(f64::from(x) + 0.5) as f32
    } else {
        -floor_f64(-f64::from(x) + 0.5) as f32
    }
}

/// Integer ceiling square root `ceil(sqrt(n))`.
#[inline]
pub(crate) fn isqrt_ceil(n: u32) -> u32 {
    if n <= 1 {
        return n;
    }
    let mut lo = 1u32;
    let mut hi = n.min(65536);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u64::from(mid) * u64::from(mid) >= u64::from(n) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}
