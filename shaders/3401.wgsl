
#define BUFFER_A 1
#define RES 300
#define SCALE (1 / custom.scale)

#storage PREVIOUS_SCALE f32
#storage VOXEL_PASS_TEXTURE array<array<array<f32, RES>, RES>, RES>

#define CAMERA_ORIGIN vec3f(0,0,3)

const EPS = 0.001;
const FAR = 20.0;
const PI = 3.1415926;

fn rotX(p: vec3f, a: f32) -> vec3f {
    let r = p.yz * cos(a) + vec2f(-p.z, p.y) * sin(a);
    return vec3f(p.x, r);
}

fn rotY(p: vec3f, a: f32) -> vec3f {
    let r = p.xz * cos(a) + vec2f(-p.z, p.x) * sin(a);
    return vec3f(r.x, p.y, r.y);
}

fn rotM(p: vec3f, m: vec2f) -> vec3f {
    return rotY(rotX(p, -PI * m.y), 2.0 * PI * m.x);
}

fn sdSphere(p: vec3f, r: f32) -> f32 {
    return length(p) - r;
}

fn sdBox(p: vec3f, b: vec3f) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3f(0.0))) +
           min(max(q.x, max(q.y, q.z)), 0.0);
}

fn opSubtract(d1: f32, d2: f32) -> f32 {
    return max(d1, -d2);
}

fn opLimArray(p: vec3f, c: f32, lim: vec3f) -> vec3f {
    return p - c * clamp(round(p / c), -lim, lim);
}

fn map(p0: vec3f) -> f32 {
    let p = p0;
    return opSubtract(sdBox(p, vec3f(1.0)), sdSphere(p, 1.3));
}


fn hash31(p: vec3u) -> f32 {
    var h = p.x * 374761393u +
            p.y * 668265263u +
            p.z * 2147483647u;

    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);

    return f32(h) / 4294967295.0;
}

fn randomVoxelColor(id: vec3u) -> vec3f {
    return vec3f(
        hash31(id + vec3u(1u, 0u, 0u)),
        hash31(id + vec3u(0u, 1u, 0u)),
        hash31(id + vec3u(0u, 0u, 1u))
    );
}

fn worldToVoxelId(p: vec3f) -> vec3u {
    return vec3u(clamp(
        floor(worldToVoxel(p)),
        vec3f(0.0),
        vec3f(f32(RES - 1))
    ));
}

// --------------------------------------------------
// VOXEL GRID
// --------------------------------------------------

// World-space position of the first voxel center.
fn voxelOrigin() -> vec3f {
    return vec3f(0) -
        vec3f(f32(RES - 1) * 0.5 * SCALE);
}

// Convert voxel coordinates to world coordinates.
fn voxelToWorld(id: vec3u) -> vec3f {
    return voxelOrigin() + vec3f(id) * SCALE;
}

// Convert world coordinates to voxel coordinates.
fn worldToVoxel(p: vec3f) -> vec3f {
    return (p - voxelOrigin()) / SCALE;
}

// Read one voxel.
fn readVoxel(id: vec3u) -> f32 {
    return VOXEL_PASS_TEXTURE[id.x][id.y][id.z];
}

// Trilinear interpolation of the voxel grid.
fn sampleVoxel(p: vec3f) -> f32 {
    let q = worldToVoxel(p);

    let base = vec3u(floor(q));
    let next = min(base + vec3u(1u), vec3u(RES - 1u));

    let f = fract(q);

    let d000 = readVoxel(vec3u(base.x, base.y, base.z));
    let d100 = readVoxel(vec3u(next.x, base.y, base.z));
    let d010 = readVoxel(vec3u(base.x, next.y, base.z));
    let d110 = readVoxel(vec3u(next.x, next.y, base.z));

    let d001 = readVoxel(vec3u(base.x, base.y, next.z));
    let d101 = readVoxel(vec3u(next.x, base.y, next.z));
    let d011 = readVoxel(vec3u(base.x, next.y, next.z));
    let d111 = readVoxel(vec3u(next.x, next.y, next.z));

    let d00 = mix(d000, d100, f.x);
    let d10 = mix(d010, d110, f.x);
    let d01 = mix(d001, d101, f.x);
    let d11 = mix(d011, d111, f.x);

    let d0 = mix(d00, d10, f.y);
    let d1 = mix(d01, d11, f.y);

    return mix(d0, d1, f.z);
}

// --------------------------------------------------
// VOXEL NORMAL
// --------------------------------------------------

fn voxelNormal(p: vec3f) -> vec3f {
    let e = SCALE;

    return normalize(vec3f(
        sampleVoxel(p + vec3f(e, 0.0, 0.0)) -
        sampleVoxel(p - vec3f(e, 0.0, 0.0)),

        sampleVoxel(p + vec3f(0.0, e, 0.0)) -
        sampleVoxel(p - vec3f(0.0, e, 0.0)),

        sampleVoxel(p + vec3f(0.0, 0.0, e)) -
        sampleVoxel(p - vec3f(0.0, 0.0, e))
    ));
}

// --------------------------------------------------
// VOXEL RAYMARCH
// --------------------------------------------------

fn marchVoxel(ro: vec3f, rd: vec3f) -> vec2f {

    let bmin = voxelOrigin();
    let bmax = bmin + vec3f(f32(RES - 1) * SCALE);

    let t0 = (bmin - ro) / rd;
    let t1 = (bmax - ro) / rd;

    let tmin = min(t0, t1);
    let tmax = max(t0, t1);

    let t_enter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
    let t_exit = min(min(tmax.x, tmax.y), tmax.z);

    if (t_exit < t_enter) {
        return vec2f(FAR, 0.0);
    }

    var s = t_enter;

    for (var i = 0; i < 256; i++) {

        if (s > t_exit || s > FAR) {
            break;
        }

        let p = ro + rd * s;
        let d = sampleVoxel(p);

        if (d < EPS) {
            return vec2f(s, 1.0);
        }

        // s += max(d, EPS);
        s += max(d * 0.8, EPS);
    }

    return vec2f(FAR, 0.0);
}

// --------------------------------------------------
// VOXEL COMPUTE PASS
// --------------------------------------------------

// #dispatch_once voxel_pass
#workgroup_count voxel_pass 60 60 60
@compute @workgroup_size(5, 5, 5)
fn voxel_pass(@builtin(global_invocation_id) id: vec3u) {

    if PREVIOUS_SCALE != custom.scale {
    // PREVIOUS_SCALE = custom.scale;
    let p = voxelToWorld(id);
    let d = map(p);
    VOXEL_PASS_TEXTURE[id.x][id.y][id.z] = d;
    }
}

// --------------------------------------------------
// MAIN IMAGE
// --------------------------------------------------

@compute @workgroup_size(16, 16)
fn main_image(@builtin(global_invocation_id) id: vec3u) {

    if (id.x >= SCREEN_WIDTH || id.y >= SCREEN_HEIGHT) {
        return;
    }

    let uv = (
        2.0 * (vec2f(id.xy) + 0.5) -
        vec2f(SCREEN_WIDTH, SCREEN_HEIGHT)
    ) / f32(SCREEN_WIDTH);

    let rotation =
        vec2f(mouse.pos) /
        vec2f(SCREEN_WIDTH, SCREEN_HEIGHT) - 0.5;

    var ro = CAMERA_ORIGIN;

    var rd = normalize(vec3f(
        uv.x,
        uv.y,
        -2.0 * mouse.zoom
    ));

    ro = rotM(ro, rotation);
    rd = rotM(rd, rotation);

    let hit = marchVoxel(ro, rd);

    var col = vec3f(0.439, 0.51, 0.561);

if hit.y > 0.01 {
    let p = ro + rd * hit.x;
    let n = voxelNormal(p);

    let voxel_id = worldToVoxelId(p);

    let base_color = vec3f(0.78, 0.439, 0.608) + (randomVoxelColor(voxel_id) * 0.5 );

    let light_dir = normalize(vec3f(1.0, 1.0, 0.0));
    let diffuse = max(dot(n, light_dir), 0.0);

    let ambient = 0.2;

    col = base_color * (ambient + diffuse * 0.8);
}

    textureStore(
        screen,
        vec2u(id.x, SCREEN_HEIGHT - 1u - id.y),
        vec4f(col, 1.0)
    );
}
