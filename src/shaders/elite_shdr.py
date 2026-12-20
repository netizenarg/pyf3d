"""Shaders for elite mobs and their energy weapons.

Elite mobs are armoured brutes with glowing cracks and eyes.  The shader keeps
the same procedural, asset-free style as the rest of the game: dark basalt
armour, a pulsing ember glow in the seams and a view-dependent rim light.
"""

ELITE_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uLightDir;
uniform float uLightIntensity;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vLocalPos;
out float vDiffuse;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = mat3(uModel) * aNormal;
    vLocalPos = aPos;

    float diff = max(dot(normalize(vNormal), normalize(uLightDir)), 0.0);
    vDiffuse = max(diff * uLightIntensity, 0.22);

    gl_Position = uProjection * uView * worldPos;
}
"""

ELITE_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vLocalPos;
in float vDiffuse;

uniform vec3 uColor;
uniform vec3 uGlowColor;
uniform vec3 uCameraPos;
uniform float uAlpha;
uniform float uEmissive;
uniform float uTime;

out vec4 FragColor;

void main() {
    vec3 normal = normalize(vNormal);
    vec3 viewDir = normalize(uCameraPos - vWorldPos);

    // Basalt plates with a soft, slow breathing pulse.
    float pulse = 0.82 + 0.18 * sin(uTime * 1.9 + vLocalPos.y * 5.0);
    vec3 base = uColor * vDiffuse * pulse;

    // Thin glowing cracks running through the armour.
    float seamA = sin(vLocalPos.x * 11.0 + vLocalPos.y * 3.7)
                * sin(vLocalPos.z * 8.0 - vLocalPos.y * 4.3);
    float seamB = sin(vLocalPos.z * 13.0 + vLocalPos.x * 2.1)
                * cos(vLocalPos.y * 9.0 + 1.4);
    float crack = smoothstep(0.90, 0.995, abs(seamA))
                + smoothstep(0.925, 1.0, abs(seamB));
    crack = clamp(crack, 0.0, 1.0) * (0.55 + 0.45 * pulse);

    // Rim light keeps the silhouette readable in dark terrain.
    float rim = pow(1.0 - max(dot(normal, viewDir), 0.0), 2.0);
    vec3 glow = uGlowColor * (crack * 0.65 + rim * 0.55 + uEmissive * 1.35);
    vec3 color = base + glow;

    FragColor = vec4(color, clamp(uAlpha, 0.0, 1.0));
}
"""

POWER_AMMO_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
void main() {
    gl_Position = uProjection * uView * uModel * vec4(aPos, 1.0);
}
"""

POWER_AMMO_FRAGMENT_SHADER_SRC = """
#version 330 core
out vec4 FragColor;
void main() {
    FragColor = vec4(0.88, 0.42, 1.0, 1.0);
}
"""
