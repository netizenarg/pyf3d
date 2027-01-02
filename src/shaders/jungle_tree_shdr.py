"""Shaders for the three jungle tree models.

Each tree species compiles its own program so it can tune wind response and
foliage tint independently while sharing the same vertex layout as every other
procedural jungle mesh.
"""

_TREE_VERTEX_TEMPLATE = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec2 aUV;
layout(location = 4) in float aSway;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uLightDir;
uniform float uLightIntensity;
uniform float uTime;
uniform float uWindStrength;

out vec4 vColor;
out vec3 vWorldPos;
out vec2 vUV;
out float vBrightness;
out float vSway;

void main() {
    vec3 worldNormal = normalize(mat3(uModel) * aNormal);
    vec3 lightDir = normalize(uLightDir);
    float diff = max(dot(worldNormal, lightDir), 0.0) * uLightIntensity;
    float ambient = 0.28 + 0.12 * aNormal.y;
    vBrightness = max(diff, ambient);

    vec4 worldPos = uModel * vec4(aPos, 1.0);
    float wind = sin(uTime * 1.35 + worldPos.x * 0.31 + worldPos.z * 0.23);
    float gust = 0.75 + 0.25 * sin(uTime * 0.47 + worldPos.x * 0.07);
    float amount = aSway * uWindStrength * __WIND_SCALE__;
    worldPos.x += wind * amount * gust;
    worldPos.z += cos(uTime * 1.1 + worldPos.x * 0.19) * amount * 0.55 * gust;

    vWorldPos = worldPos.xyz;
    vColor = aColor;
    vUV = aUV;
    vSway = aSway;
    gl_Position = uProjection * uView * worldPos;
}
"""

_TREE_FRAGMENT_TEMPLATE = """
#version 330 core
in vec4 vColor;
in vec3 vWorldPos;
in vec2 vUV;
in float vBrightness;
in float vSway;
out vec4 FragColor;

uniform vec3 uCameraPos;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

const vec3 LEAF_TINT = vec3(__LEAF_TINT__);
__STYLE_NOTE__

void main() {
    vec3 base = vColor.rgb * mix(vec3(1.0), LEAF_TINT, clamp(vSway, 0.0, 1.0));
    float dapple = 1.0;
    if (vSway > 0.05) {
        dapple = 0.86 + 0.14
            * sin(vWorldPos.y * 2.7 + vUV.x * 9.0 + vUV.y * 5.0)
            * sin(vWorldPos.x * 1.7 + vWorldPos.z * 1.3);
    }
    vec3 lit = base * vBrightness * dapple;
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);
    FragColor = vec4(mix(lit, uFogColor, fog), vColor.a);
}
"""


def _make_tree_shaders(wind_scale, leaf_tint, note):
    vertex = _TREE_VERTEX_TEMPLATE.replace("__WIND_SCALE__", f"{wind_scale:.2f}")
    tint = ", ".join(f"{component:.3f}" for component in leaf_tint)
    fragment = (_TREE_FRAGMENT_TEMPLATE
                .replace("__LEAF_TINT__", tint)
                .replace("__STYLE_NOTE__", note))
    return vertex, fragment


KAPOK_TREE_VERTEX_SHADER_SRC, KAPOK_TREE_FRAGMENT_SHADER_SRC = _make_tree_shaders(
    0.85,
    (0.93, 1.08, 0.90),
    "// Kapok: heavy tiered rainforest canopy.",
)

BANYAN_TREE_VERTEX_SHADER_SRC, BANYAN_TREE_FRAGMENT_SHADER_SRC = _make_tree_shaders(
    0.95,
    (0.82, 0.96, 0.84),
    "// Banyan: thick shade crown with hanging aerial roots.",
)

PALM_TREE_VERTEX_SHADER_SRC, PALM_TREE_FRAGMENT_SHADER_SRC = _make_tree_shaders(
    1.25,
    (1.06, 1.04, 0.80),
    "// Palm: long fronds that catch the breeze.",
)

TREE_SHADER_SOURCES = {
    "kapok": (KAPOK_TREE_VERTEX_SHADER_SRC, KAPOK_TREE_FRAGMENT_SHADER_SRC),
    "banyan": (BANYAN_TREE_VERTEX_SHADER_SRC, BANYAN_TREE_FRAGMENT_SHADER_SRC),
    "palm": (PALM_TREE_VERTEX_SHADER_SRC, PALM_TREE_FRAGMENT_SHADER_SRC),
}
