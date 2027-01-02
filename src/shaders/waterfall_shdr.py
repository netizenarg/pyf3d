WATERFALL_VERTEX_SHADER_SRC = """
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

out vec4 vColor;
out vec3 vWorldPos;
out vec2 vUV;
out float vSway;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    float wobble = sin(uTime * 3.0 + aUV.y * 14.0 + aUV.x * 6.0);
    float flutter = sin(uTime * 2.2 + aUV.y * 10.0);
    worldPos.x += wobble * 0.030 * aSway;
    worldPos.z += flutter * 0.025 * aSway;
    vWorldPos = worldPos.xyz;
    vColor = aColor;
    vUV = aUV;
    vSway = aSway;
    gl_Position = uProjection * uView * worldPos;
}
"""

WATERFALL_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec4 vColor;
in vec3 vWorldPos;
in vec2 vUV;
in float vSway;
out vec4 FragColor;

uniform float uTime;
uniform vec3 uCameraPos;
uniform vec3 uFogColor;
uniform float uFogStart;
uniform float uFogEnd;

void main() {
    // Two overlapping streaks scrolling down the sheet.
    float stream = vUV.y * 7.0 + uTime * 3.2;
    float streakA = 0.5 + 0.5 * sin(stream * 2.0 + sin(vUV.x * 9.0 + uTime * 1.3) * 1.8);
    float streakB = 0.5 + 0.5 * sin(stream * 5.0 - vUV.x * 17.0 + uTime * 2.5);
    float foam = smoothstep(0.35, 0.95, streakA * 0.70 + streakB * 0.30);
    vec3 deepWater = vec3(0.14, 0.36, 0.46);
    vec3 foamColor = vec3(0.84, 0.95, 1.0);
    vec3 color = mix(deepWater, foamColor, foam);
    color = mix(color, vColor.rgb, 0.30);
    float edge = smoothstep(0.0, 0.14, vUV.x) * smoothstep(1.0, 0.86, vUV.x);
    float alpha = (0.55 + 0.40 * foam) * edge;
    float dist = distance(vWorldPos, uCameraPos);
    float fog = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 0.001), 0.0, 1.0);
    FragColor = vec4(mix(color, uFogColor, fog), alpha);
}
"""
