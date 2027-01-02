HOUSE_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;   // RGBA

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uLightDir;
uniform float uLightIntensity;

out vec4 vColor;
out float vBrightness;
out vec3 vLocalPos;
out vec3 vNormal;

void main() {
    vec3 normal = normalize(mat3(uModel) * aNormal);
    vec3 lightDir = normalize(uLightDir);
    float diff = max(dot(normal, lightDir), 0.0);
    diff = diff * uLightIntensity;
    float ambient = 0.3;
    vBrightness = max(diff, ambient);
    vColor = aColor;
    vLocalPos = aPos;
    vNormal = aNormal;
    gl_Position = uProjection * uView * uModel * vec4(aPos, 1.0);
}
"""

HOUSE_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec4 vColor;
in float vBrightness;
in vec3 vLocalPos;
in vec3 vNormal;
out vec4 FragColor;

void main() {
    vec3 color = vColor.rgb;

    // Sloped, upward-facing surfaces belong to the thatch roof.  A procedural
    // straw weave keeps the roof from looking like painted clay.
    float roofMask = smoothstep(0.06, 0.28, vNormal.y);
    float rows = 0.86 + 0.14 * sin(vLocalPos.y * 42.0);
    float weave = 0.88 + 0.12 * sin(vLocalPos.x * 17.0 + vLocalPos.z * 17.0);
    color *= mix(1.0, rows * weave, roofMask);

    // Rough plaster on the curved walls.
    float wallMask = 1.0 - roofMask;
    float plaster = 0.96 + 0.04 * sin(vLocalPos.y * 31.0 + vLocalPos.x * 7.0);
    color *= mix(1.0, plaster, wallMask);

    FragColor = vec4(color * vBrightness, vColor.a);
}
"""
