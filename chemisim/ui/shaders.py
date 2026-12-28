"""WGSL-шейдеры для wgpu (Vulkan): сферы-импостеры (GPU instancing),
линии связей, 3D-меши (посуда/приборы) и HUD-квады (текстовый атлас).

Сферы рисуются как billboard-квады: сотни тысяч атомов = ОДИН draw call
(instance_count = N), геометрия шара восстанавливается во фрагментном
шейдере (нормаль из UV, освещение, антиалиасинг края).
"""
from __future__ import annotations

# ── Единый блок камеры для всех 3D-конвейеров ──────────────────────────────
CAMERA_BLOCK = """
struct Camera {
    view : mat4x4f,
    proj : mat4x4f,
    cam_pos : vec3f,
    _pad : f32,
};
@group(0) @binding(0) var<uniform> cam : Camera;
"""

# ── Сферы-импостеры (атомы, ионы, электроны, фотоны, кварки) ──────────────
SPHERE_VS = CAMERA_BLOCK + """
struct VSIn {
    @location(0) corner : vec2f,     // [-1..1]² углы квада
    @location(1) i_pos_r : vec4f,    // xyz — позиция (м), w — радиус (м)
    @location(2) i_col_e : vec4f,    // rgb — цвет, a — эмиссия (свечение)
};
struct VSOut {
    @builtin(position) pos : vec4f,
    @location(0) local : vec2f,
    @location(1) color : vec3f,
    @location(2) emissive : f32,
};
@vertex
fn vs_main(v : VSIn) -> VSOut {
    var out : VSOut;
    var pcs = cam.view * vec4f(v.i_pos_r.xyz, 1.0);
    // атом позади/около камеры (z >= -r): уводим за far — отсекается целиком,
    // иначе 1/max(0.0001,-z) даёт гигантский квад, заливающий весь кадр
    if (pcs.z > -v.i_pos_r.w) {
        out.pos = vec4f(0.0, 0.0, 2.0, 1.0);
        out.local = v.corner;
        out.color = v.i_col_e.rgb;
        out.emissive = 0.0;
        return out;
    }
    let s = cam.proj[0][0] / max(0.0001, -pcs.z);   // перспективный масштаб
    pcs.x += v.corner.x * v.i_pos_r.w * s;
    pcs.y += v.corner.y * v.i_pos_r.w * s;
    out.pos = cam.proj * pcs;
    out.local = v.corner;
    out.color = v.i_col_e.rgb;
    out.emissive = v.i_col_e.a;
    return out;
}
"""

SPHERE_FS = """
struct VSOut {
    @builtin(position) pos : vec4f,
    @location(0) local : vec2f,
    @location(1) color : vec3f,
    @location(2) emissive : f32,
};
@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
    let r2 = dot(in.local, in.local);
    if (r2 > 1.0) { discard; }
    let nz = sqrt(1.0 - r2);
    let n = vec3f(in.local.x, in.local.y, nz);
    let l = normalize(vec3f(0.45, 0.65, 0.61));
    let lam = max(dot(n, l), 0.0);
    let rim = pow(1.0 - nz, 3.0);
    var col = in.color * (0.22 + 0.85 * lam) + vec3f(rim * 0.35);
    col = col + in.color * in.emissive * 1.2;        // свечение (фотоны, пламя)
    let alpha = 1.0 - smoothstep(0.90, 1.0, r2);     // сглаженный край
    return vec4f(col, alpha);
}
"""

# ── Линии (связи, оболочки Бора, луч лазера) ───────────────────────────────
LINE_VS = CAMERA_BLOCK + """
struct VSIn {
    @location(0) pos : vec3f,
    @location(1) color : vec4f,
};
struct VSOut {
    @builtin(position) pos : vec4f,
    @location(0) color : vec4f,
};
@vertex
fn vs_main(v : VSIn) -> VSOut {
    var out : VSOut;
    out.pos = cam.proj * cam.view * vec4f(v.pos, 1.0);
    out.color = v.color;
    return out;
}
"""

LINE_FS = """
struct VSOut {
    @builtin(position) pos : vec4f,
    @location(0) color : vec4f,
};
@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
    return in.color;
}
"""

# ── 3D-меши (стекло посуды, металл приборов) ───────────────────────────────
MESH_VS = CAMERA_BLOCK + """
struct VSIn {
    @location(0) pos : vec3f,
    @location(1) color : vec4f,
};
struct VSOut {
    @builtin(position) pos : vec4f,
    @location(0) color : vec4f,
};
@vertex
fn vs_main(v : VSIn) -> VSOut {
    var out : VSOut;
    out.pos = cam.proj * cam.view * vec4f(v.pos, 1.0);
    out.color = v.color;
    return out;
}
"""

MESH_FS = """
struct VSOut {
    @builtin(position) pos : vec4f,
    @location(0) color : vec4f,
};
@fragment
fn fs_main(in : VSOut) -> @location(0) vec4f {
    return in.color;
}
"""

# ── HUD-квады (текст из атласа) ────────────────────────────────────────────
QUAD_VS = """
struct QuadIn {
    @location(0) pos : vec2f,    // экранные координаты [0..1]²
    @location(1) uv : vec2f,
    @location(2) color : vec4f,
};
struct QuadOut {
    @builtin(position) pos : vec4f,
    @location(0) uv : vec2f,
    @location(1) color : vec4f,
};
@vertex
fn vs_main(v : QuadIn) -> QuadOut {
    var out : QuadOut;
    out.pos = vec4f(v.pos.x * 2.0 - 1.0, v.pos.y * 2.0 - 1.0, 0.0, 1.0);
    out.uv = v.uv;
    out.color = v.color;
    return out;
}
"""

QUAD_FS = """
struct QuadOut {
    @builtin(position) pos : vec4f,
    @location(0) uv : vec2f,
    @location(1) color : vec4f,
};
@group(0) @binding(0) var tex : texture_2d<f32>;
@group(0) @binding(1) var samp : sampler;
@fragment
fn fs_main(in : QuadOut) -> @location(0) vec4f {
    let t = textureSample(tex, samp, in.uv);
    return vec4f(in.color.rgb, in.color.a * t.a);
}
"""

# ── Куб каркас (границы сосуда) ────────────────────────────────────────────
LINE_LOOP_VS = LINE_VS
LINE_LOOP_FS = LINE_FS
