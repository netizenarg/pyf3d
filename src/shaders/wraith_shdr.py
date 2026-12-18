WRAITH_VERTEX_SHADER_SRC = """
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
    diff = diff * uLightIntensity;
    vDiffuse = max(diff, 0.25);

    gl_Position = uProjection * uView * worldPos;
}
"""

# Ghostly body: translucent base colour plus a view-dependent rim glow so the
# silhouette stays readable at night.  uEmissive lets the same program draw the
# glowing eyes without a second shader program.
WRAITH_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vLocalPos;
in float vDiffuse;

uniform vec3 uColor;
uniform vec3 uCameraPos;
uniform float uAlpha;
uniform float uEmissive;
uniform float uTime;

out vec4 FragColor;

void main() {
    vec3 normal = normalize(vNormal);
    vec3 viewDir = normalize(uCameraPos - vWorldPos);
    float rim = pow(1.0 - max(dot(normal, viewDir), 0.0), 2.2);

    // Slow vertical shimmer travelling through the ectoplasm.
    float shimmer = 0.82 + 0.18 * sin(uTime * 3.0 + vLocalPos.y * 7.0);
    vec3 base = uColor * vDiffuse * shimmer;
    vec3 glow = uColor * (rim * 0.9 + uEmissive);

    float alpha = uAlpha * (0.55 + 0.45 * rim);
    FragColor = vec4(base + glow, clamp(alpha, 0.0, 1.0));
}
"""

WRAITH_AURA_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out vec2 vLocal;

void main() {
    vLocal = aPos.xz;
    gl_Position = uProjection * uView * uModel * vec4(aPos, 1.0);
}
"""

# Flat ring of spectral mist drawn under a floating wraith.
WRAITH_AURA_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec2 vLocal;

uniform vec3 uColor;
uniform float uAlpha;
uniform float uTime;

out vec4 FragColor;

void main() {
    float radius = length(vLocal);
    float ring = smoothstep(0.35, 0.72, radius) * (1.0 - smoothstep(0.72, 1.0, radius));
    float pulse = 0.72 + 0.28 * sin(uTime * 3.0 - radius * 8.0);
    float alpha = ring * pulse * uAlpha;
    FragColor = vec4(uColor, clamp(alpha, 0.0, 1.0));
}
"""
