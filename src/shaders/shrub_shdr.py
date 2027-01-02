SHRUB_VERTEX_SHADER_SRC = """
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
    float ambient = 0.30 + 0.12 * worldNormal.y;
    vBrightness = max(diff, ambient);

    vec4 worldPos = uModel * vec4(aPos, 1.0);
    float wind = sin(uTime * 2.1 + worldPos.x * 1.3 + worldPos.z * 1.1);
    float flutter = 0.8 + 0.2 * sin(uTime * 3.7 + worldPos.x * 2.3);
    float amount = aSway * uWindStrength;
    worldPos.x += wind * amount * 0.16 * flutter;
    worldPos.z += cos(uTime * 1.7 + worldPos.z * 1.2) * amount * 0.12 * flutter;

    vWorldPos = worldPos.xyz;
    vColor = aColor;
    vUV = aUV;
    vSway = aSway;
    gl_Position = uProjection * uView * worldPos;
}
"""

SHRUB_FRAGMENT_SHADER_SRC = """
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
    float speckle = 0.86 + 0.14
        * sin(vWorldPos.x * 5.3 + vUV.x * 4.0)
        * sin(vWorldPos.z * 4.7 + vUV.y * 3.0);
    vec3 lit = vColor.rgb * vBrightness * speckle;
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);
    FragColor = vec4(mix(lit, uFogColor, fog), vColor.a);
}
"""
