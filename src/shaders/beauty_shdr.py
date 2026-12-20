BEAUTY_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uLightDir;
uniform float uLightIntensity;

out vec3 vColor;
out float vBrightness;

void main() {
    vec3 normal = normalize(mat3(uModel) * aNormal);
    vec3 lightDir = normalize(uLightDir);
    float diff = max(dot(normal, lightDir), 0.0) * uLightIntensity;
    // Keep the tiny decorative models readable even when they face away
    // from the sun.
    vBrightness = max(diff, 0.42);
    vColor = aColor;
    gl_Position = uProjection * uView * uModel * vec4(aPos, 1.0);
}
"""

BEAUTY_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec3 vColor;
in float vBrightness;
out vec4 FragColor;

uniform float uAlpha;

void main() {
    FragColor = vec4(vColor * vBrightness, uAlpha);
}
"""
