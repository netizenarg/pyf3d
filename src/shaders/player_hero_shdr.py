# Smooth-shaded hero shader.
#
# There are no textures, particles or aura passes.  The mesh carries a
# per-vertex colour and a small glow factor used only by eyes (the golem's
# eyes are the brightest).  Lighting is deliberately soft so the sculpted
# anatomy of the body and face reads clearly.

PLAYER_HERO_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in float aGlow;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uLightDir;
uniform vec3 uCameraPos;
uniform float uLightIntensity;

out vec3 vColor;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vec3 normal = normalize(mat3(uModel) * aNormal);
    vec3 lightDir = normalize(uLightDir);
    vec3 viewDir = normalize(uCameraPos - worldPos.xyz);

    float diff = max(dot(normal, lightDir), 0.0) * uLightIntensity;
    float ambient = 0.42 + 0.16 * uLightIntensity;
    float rim = pow(1.0 - max(dot(normal, viewDir), 0.0), 4.0);

    vec3 lit = aColor * (ambient + diff * 0.75);
    lit += aColor * rim * 0.22;
    lit += aColor * aGlow * 1.15;

    vColor = lit;
    gl_Position = uProjection * uView * worldPos;
}
"""

PLAYER_HERO_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec3 vColor;
out vec4 FragColor;

void main() {
    vec3 color = vec3(1.0) - exp(-vColor * 1.25);
    FragColor = vec4(color, 1.0);
}
"""
