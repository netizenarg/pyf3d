SPRING_VERTEX_SHADER_SRC = """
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

out vec4 vColor;
out vec3 vWorldPos;
out vec2 vUV;
out float vBrightness;
out float vSway;

void main() {
    vec3 worldNormal = normalize(mat3(uModel) * aNormal);
    vec3 lightDir = normalize(uLightDir);
    float diff = max(dot(worldNormal, lightDir), 0.0) * uLightIntensity;
    float ambient = 0.32 + 0.12 * worldNormal.y;
    vBrightness = max(diff, ambient);

    vec4 worldPos = uModel * vec4(aPos, 1.0);
    // Flowing parts (aSway > 0.15) bubble and surge; rock/bamboo stays rigid.
    float flowPart = smoothstep(0.15, 0.6, aSway);
    float surge = sin(uTime * 3.1 + worldPos.y * 6.0 + aUV.y * 5.0);
    worldPos.y += surge * 0.035 * flowPart;
    worldPos.x += sin(uTime * 2.2 + aPos.y * 8.0 + aUV.y * 4.0) * 0.025 * flowPart;
    worldPos.z += cos(uTime * 2.7 + aPos.y * 7.0 + aUV.y * 3.0) * 0.020 * flowPart;

    vWorldPos = worldPos.xyz;
    vColor = aColor;
    vUV = aUV;
    vSway = aSway;
    gl_Position = uProjection * uView * worldPos;
}
"""

SPRING_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec4 vColor;
in vec3 vWorldPos;
in vec2 vUV;
in float vBrightness;
in float vSway;
out vec4 FragColor;

uniform float uTime;
uniform vec3 uCameraPos;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

void main() {
    vec3 color = vColor.rgb * vBrightness;
    if (vSway > 0.15) {
        // Bright streaks travelling through the flowing water.
        float streak = 0.5 + 0.5
            * sin((vUV.y * 7.0 - uTime * 5.0) + vUV.x * 12.0);
        float glint = pow(streak, 4.0);
        color = mix(color, vec3(0.86, 0.97, 1.0), glint * 0.55);
        color += vec3(0.06, 0.12, 0.14) * streak;
    }
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);
    FragColor = vec4(mix(color, uFogColor, fog), 1.0);
}
"""
