STONE_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;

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
    float ambient = 0.26 + 0.10 * worldNormal.y;
    vBrightness = max(diff, ambient);
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = worldNormal;
    vColor = aColor;
    gl_Position = uProjection * uView * worldPos;
}
"""

STONE_FRAGMENT_SHADER = """
#version 330 core
in vec4 vColor;
in vec3 vWorldPos;
in vec3 vNormal;
in float vBrightness;
out vec4 FragColor;

uniform vec3 uColor;
uniform vec3 uCameraPos;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

void main() {
    // Small procedural grain keeps the rocks from looking like flat plastic.
    float grain = 0.93 + 0.07
        * sin(vWorldPos.x * 7.1 + vWorldPos.y * 5.3)
        * sin(vWorldPos.z * 6.7 - vWorldPos.y * 4.1);
    vec3 lit = vColor.rgb * uColor * vBrightness * grain;
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);
    FragColor = vec4(mix(lit, uFogColor, fog), vColor.a);
}
"""
