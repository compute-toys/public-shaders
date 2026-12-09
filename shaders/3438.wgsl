// f32e: float mantissa + int base-2 exponent (no full integer mantissa).
struct f32e {
    m: f32,
    e: i32,
}
struct complex {
    x: f32e,
    y: f32e,
}
fn to_f32e(x: f32) -> f32e {
    if (x == 0.0) {
        return f32e(0.0, 0);
    }
    let r = frexp(x);
    return f32e(r.fract, r.exp);
}
fn to_f32(a: f32e) -> f32 {
    if (a.m == 0.0) {
        return 0.0;
    }
    if (a.e > 128) {
        return select(-1e38, 1e38, a.m > 0.0);
    }
    if (a.e < -128) {
        return 0.0;
    }
    return ldexp(a.m, a.e);
}
fn fnorm(a: f32e) -> f32e {
    if (a.m == 0.0) {
        return f32e(0.0, 0);
    }
    let r = frexp(a.m);
    return f32e(r.fract, a.e + r.exp);
}
fn fmul(a: f32e, b: f32e) -> f32e {
    return fnorm(f32e(a.m * b.m, a.e + b.e));
}
fn fdiv(a: f32e, b: f32e) -> f32e {
    return fnorm(f32e(a.m / b.m, a.e - b.e));
}
fn fadd(a_in: f32e, b_in: f32e) -> f32e {
    var a = a_in;
    var b = b_in;
    if (a.m == 0.0) {
        return b;
    }
    if (b.m == 0.0) {
        return a;
    }
    if (a.e < b.e) {
        let t = a;
        a = b;
        b = t;
    }
    let diff = a.e - b.e;
    if (diff > 24) {
        return a;
    }
    let bm = ldexp(b.m, -diff);
    return fnorm(f32e(a.m + bm, a.e));
}
fn fsub(a: f32e, b: f32e) -> f32e {
    return fadd(a, f32e(-b.m, b.e)); // negate mantissa only
}
fn fgt(a: f32e, thr: f32) -> bool {
    let t = to_f32e(thr);
    if (a.m == 0.0) {
        return false;
    }
    if (a.e != t.e) {
        return a.e > t.e;
    }
    return a.m > t.m;
}
fn fmul_f(a: f32e, b: f32) -> f32e {
    return fnorm(f32e(a.m * b, a.e));
}
//end



fn cadd(a: complex, b: complex) -> complex {
    return complex(fadd(a.x, b.x), fadd(a.y, b.y));
}
fn cmul(a: complex, b: complex) -> complex {
    return complex(
        fsub(fmul(a.x, b.x), fmul(a.y, b.y)),
        fadd(fmul(a.x, b.y), fmul(a.y, b.x)),
    );
}
fn cmag2(z: complex) -> f32e {
    return fadd(fmul(z.x, z.x), fmul(z.y, z.y));
}

const ZOOM: f32 = 7.4e5;
const P0: vec4f = vec4f(-2.3512555e-1, -4.171102e-9, 8.2721575e-1, -1.7312747e-8);
fn colorize(i: f32) -> vec3f {
    let v = 0.1 + 0.9 * cos(log(i * i) * vec3f(1.0, 2.0, 2.9));
    return v;
}
fn fractal(fragCoord: vec2f, screen_size: vec2u) -> vec3f {
    let res = vec2f(screen_size);
    var c = (fragCoord - 0.5 * res) / ZOOM / res.y + P0.xz;
    var z = c;
    var o = vec3f(0.0);
    for (var i = 0; i < 1000; i++) {
        z = vec2f(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        if (dot(z, z) > 4.0) {
            o = colorize(f32(i) / 1000.0);
            break;
        }
    }
    return o;
}
fn extended_fractal(fragCoord: vec2f, screen_size: vec2u) -> vec3f {
    let res = vec2f(screen_size);
    // scale = 1 / (zoom * res.y) in f32e so tiny scales stay representable.
    let scale = fdiv(to_f32e(1.0), fmul(to_f32e(ZOOM), to_f32e(res.y)));
    let cx = fadd(
        fmul(to_f32e(fragCoord.x - 0.5 * res.x), scale),
        to_f32e(P0.x + P0.y),
    );
    let cy = fadd(
        fmul(to_f32e(fragCoord.y - 0.5 * res.y), scale),
        to_f32e(P0.z + P0.w),
    );
    let c = complex(cx, cy);
    var z = complex(to_f32e(0.0), to_f32e(0.0));
    var o = vec3f(0.0);
    for (var i = 0; i < 1000; i++) {
        z = cadd(cmul(z, z), c);
        if (fgt(cmag2(z), 4.0)) {
            o = colorize(f32(i) / 1000.0);
            break;
        }
    }
    return o;
}
fn perturb_fractal(fragCoord: vec2f, screen_size: vec2u) -> vec3f {
    let res = vec2f(screen_size);
    let scale = 1.0 / (ZOOM * res.y);
    let C0 = vec2f(P0.x + P0.y, P0.z + P0.w);
    let dc = vec2f(
        (fragCoord.x - 0.5 * res.x) * scale,
        (fragCoord.y - 0.5 * res.y) * scale,
    );
    var Z = vec2f(0.0);
    var z = vec2f(0.0);
    var o = vec3f(0.0);
    for (var i = 0; i < 1000; i++) {
        let Zz = Z + z;
        let Zz2 = dot(Zz, Zz);
        if (Zz2 > 4.0) {
            o = colorize(f32(i) / 1000.0);
            break;
        }
        var Zref = Z;
        var zr = z;
        var rebased = false;
        if (Zz2 < dot(z, z)) {
            zr = Zz;
            Zref = vec2f(0.0);
            rebased = true;
        }
        let tw = 2.0 * Zref + zr;
        z = vec2f(tw.x * zr.x - tw.y * zr.y, tw.x * zr.y + tw.y * zr.x) + dc;
        if (rebased) {
            Z = C0;
        } else {
            Z = vec2f(Z.x * Z.x - Z.y * Z.y, 2.0 * Z.x * Z.y) + C0;
        }
    }
    return o;
}

// --- Shadertoy-style bitmap font (channel0 = 16x16 ASCII atlas) ---
fn char_at(p: float2, c: int) -> float4 {
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) {
        return float4(0.0, 0.0, 0.0, 1e5);
    }
    let uv = p / 16.0 + fract(float2(float(c), float(15 - c / 16)) / 16.0);
    return textureSampleLevel(channel0, nearest, vec2f(uv.x, 1.-uv.y), 0.0);
}
fn C(U: ptr<function, float2>, O: ptr<function, float4>, c: int) {
    (*U).x -= 0.5;
    *O += char_at(*U, 96 + c);
}
fn text(uv: float2) -> float4 {
    var O = float4(0.0);
    let fontsize = 5.0;
    var pos = float2(1.18, 0.85);
    var U = (uv - pos) * 64.0 / fontsize;
    C(&U, &O, 2); C(&U, &O, 9); C(&U, &O, 7);
    U.x -= 0.5; // space
    C(&U, &O, 5); C(&U, &O, 24); C(&U, &O, 16); C(&U, &O, 15); C(&U, &O, 14);
    C(&U, &O, 5); C(&U, &O, 14); C(&U, &O, 20);
    pos = float2(0.0, 0.06);
    U = (uv - pos) * 64.0 / fontsize;
    C(&U, &O, 6); C(&U, &O, 12); C(&U, &O, 15); C(&U, &O, 1); C(&U, &O, 20);
    return float4(2.0 * O.r);
}

@compute @workgroup_size(16, 16)
fn main_image(@builtin(global_invocation_id) id: uint3) {
    let screen_size = uint2(textureDimensions(screen));
    if (id.x >= screen_size.x || id.y >= screen_size.y) { return; }
    let fragCoord = float2(float(id.x) + 0.5, float(screen_size.y - id.y) - 0.5);
    // Shadertoy text() used uv = fc / iResolution.y  (not .xy)
    let uv = fragCoord / float(screen_size.y);
    let uv01 = fragCoord / float2(screen_size);
    var col: float3;
    if (uv01.x + uv01.y < 1.0) {
        col = fractal(fragCoord, screen_size);
    } else {
        col = extended_fractal(fragCoord, screen_size);
    }
    col -= smoothstep(0.0025, 0.001, abs(uv01.x + uv01.y - 1.0));
    // same as: o += text(fc/iResolution.y, iChannel0);
    col += text(uv).rgb;
    col = pow(max(col, float3(0.0)), float3(2.2));
    textureStore(screen, int2(id.xy), float4(col, 1.));
}