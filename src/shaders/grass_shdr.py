GRASS_VERTEX_SHADER_SRC = """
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
    float ambient = 0.34 + 0.16 * worldNormal.y;
    vBrightness = max(diff, ambient);

    vec4 worldPos = uModel * vec4(aPos, 1.0);
    float wave = sin(uTime * 2.4 + worldPos.x * 0.55 + worldPos.z * 0.43);
    float gust = 0.75 + 0.25 * sin(uTime * 0.9 + worldPos.x * 0.11);
    float amount = aSway * uWindStrength;
    worldPos.x += wave * amount * 0.34 * gust;
    worldPos.z += sin(uTime * 1.9 + worldPos.z * 0.6) * amount * 0.20 * gust;

    vWorldPos = worldPos.xyz;
    vColor = aColor;
    vUV = aUV;
    vSway = aSway;
    gl_Position = uProjection * uView * worldPos;
}
"""

GRASS_FRAGMENT_SHADER_SRC = """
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

void main() {
    // Keep the tips bright and the roots grounded in shadow.
    float tip = smoothstep(0.0, 1.0, vUV.y);
    vec3 lit = vColor.rgb * vBrightness * (0.80 + 0.30 * tip);
    lit += vec3(0.025, 0.035, 0.010) * tip;
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);
    FragColor = vec4(mix(lit, uFogColor, fog), vColor.a);
}
"""
