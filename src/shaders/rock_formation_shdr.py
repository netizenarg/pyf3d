ROCK_FORMATION_VERTEX_SHADER_SRC = """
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

out vec4 vColor;
out vec3 vWorldPos;
out vec3 vNormal;
out float vBrightness;

void main() {
    vec3 worldNormal = normalize(mat3(uModel) * aNormal);
    vec3 lightDir = normalize(uLightDir);
    float diff = max(dot(worldNormal, lightDir), 0.0) * uLightIntensity;
    float ambient = 0.24 + 0.12 * worldNormal.y;
    vBrightness = max(diff, ambient);
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = worldNormal;
    vColor = aColor;
    gl_Position = uProjection * uView * worldPos;
}
"""

ROCK_FORMATION_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec4 vColor;
in vec3 vWorldPos;
in vec3 vNormal;
in float vBrightness;
out vec4 FragColor;

uniform vec3 uCameraPos;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

void main() {
    float grain = 0.92 + 0.08
        * sin(vWorldPos.x * 4.7 + vWorldPos.y * 3.9)
        * sin(vWorldPos.z * 5.1 - vWorldPos.y * 2.8);
    float mossNoise = 0.5 + 0.5
        * sin(vWorldPos.x * 1.7 + vWorldPos.z * 2.1 + vWorldPos.y * 0.8);
    float mossMask = smoothstep(0.15, 0.70, vNormal.y) * mossNoise;
    vec3 base = mix(vColor.rgb, vec3(0.11, 0.29, 0.08), mossMask * 0.45);
    vec3 lit = base * vBrightness * grain;
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);
    FragColor = vec4(mix(lit, uFogColor, fog), 1.0);
}
"""
