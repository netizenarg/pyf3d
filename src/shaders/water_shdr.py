WATER_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec2 aUV;
layout(location = 4) in float aSway;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform float uTime;
uniform float uWaveHeight;

out vec4 vColor;
out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUV;
out float vSway;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    float wave = sin(worldPos.x * 1.35 + uTime * 1.2) * 0.055
               + sin(worldPos.z * 1.90 - uTime * 1.6 + worldPos.x * 0.3) * 0.040;
    float ripple = sin(worldPos.x * 3.2 + uTime * 2.3) * 0.015
                 + sin(worldPos.z * 4.1 - uTime * 2.7) * 0.012;
    worldPos.y += (wave + ripple) * aSway * uWaveHeight;
    vWorldPos = worldPos.xyz;
    vNormal = normalize(mat3(uModel) * aNormal);
    vColor = aColor;
    vUV = aUV;
    vSway = aSway;
    gl_Position = uProjection * uView * worldPos;
}
"""

WATER_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec4 vColor;
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUV;
in float vSway;
out vec4 FragColor;

uniform float uTime;
uniform vec3 uCameraPos;
uniform vec3 uLightDir;
uniform float uLightIntensity;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

void main() {
    vec3 viewDir = normalize(uCameraPos - vWorldPos);
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);

    // The basin / shore skirt is rigid: draw it as a solid muddy bank.
    if (vSway < 0.001) {
        vec3 bank = vColor.rgb * (0.55 + 0.35 * max(vNormal.y, 0.0));
        FragColor = vec4(mix(bank, uFogColor, fog), 1.0);
        return;
    }

    vec3 perturbed = normalize(vNormal + vec3(
        sin(vWorldPos.x * 2.4 + uTime * 1.5) * 0.10,
        0.0,
        sin(vWorldPos.z * 2.8 - uTime * 1.2) * 0.10));
    float fresnel = pow(1.0 - clamp(dot(perturbed, viewDir), 0.0, 1.0), 2.0);
    float caustic = 0.5 + 0.5
        * sin(vWorldPos.x * 4.6 + uTime * 1.7)
        * sin(vWorldPos.z * 5.4 - uTime * 1.3);
    vec3 base = mix(vColor.rgb * 0.72, vColor.rgb * 1.35, caustic);
    base = mix(base, uFogColor + vec3(0.10, 0.16, 0.18), fresnel * 0.40);
    vec3 lightDir = normalize(uLightDir);
    float spec = pow(max(dot(reflect(-lightDir, perturbed), viewDir), 0.0), 64.0);
    base += vec3(1.0, 0.97, 0.86) * spec * uLightIntensity * 0.45;
    float alpha = clamp(vColor.a + fresnel * 0.12, 0.0, 1.0);
    FragColor = vec4(mix(base, uFogColor, fog), alpha);
}
"""
