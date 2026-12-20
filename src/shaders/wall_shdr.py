"""Shaders for the rare building weapon and the walls it creates.

The wall mesh is a single unit cube that is scaled to the requested wall
dimensions.  The fragment shader turns the local coordinates into staggered,
semi-transparent building bricks with mortar seams, per-brick colour
variation and a soft glow.  Keeping the brick pattern procedural means the
game still needs no texture assets.
"""

WALL_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aWallLocal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;

out vec3 vLocal;
out vec3 vNormal;
out vec3 vWorldPos;

void main() {
    vec4 world = uModel * vec4(aPos, 1.0);
    vWorldPos = world.xyz;
    // (brick_u, brick_v, height): the first two are already in metres and
    // aligned to the wall's own basis, so rotated/tilted slabs keep their
    // brick rows aligned with the slab instead of the world axes.
    vLocal = aWallLocal;
    vNormal = normalize(mat3(uModel) * aNormal);
    gl_Position = uProjection * uView * world;
}
"""

WALL_FRAGMENT_SHADER_SRC = """
#version 330 core
in vec3 vLocal;
in vec3 vNormal;
in vec3 vWorldPos;

uniform vec3 uCameraPos;
uniform vec3 uColor;
uniform vec3 uMortarColor;
uniform vec3 uGlowColor;
uniform vec3 uLightDir;
uniform vec3 uWallSize;
uniform float uLightIntensity;
uniform float uAlpha;
uniform float uTime;
uniform float uLevel;
uniform vec2 uCracks[5];
uniform int uCrackCount;

out vec4 FragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    vec3 normal = normalize(vNormal);

    // The mesh already provides wall-aligned brick coordinates; every face
    // (front, rim, end cap) arrives with its own two brick axes in vLocal.xy
    // and the wall-height coordinate in vLocal.z.
    vec2 uv = vLocal.xy;

    // Brick dimensions in world units.  Higher-level walls get slightly
    // larger bricks so the pattern still reads well on very long slabs.
    float levelGain = clamp((uLevel - 30.0) / 90.0, 0.0, 1.0);
    float brickW = mix(1.05, 1.65, levelGain);
    float brickH = mix(0.40, 0.58, levelGain);
    float mortar = 0.065;

    float row = floor(uv.y / brickH);
    float rowOffset = mod(row, 2.0) * 0.5 * brickW;
    vec2 cell = vec2((uv.x + rowOffset) / brickW, uv.y / brickH);
    vec2 cellFrac = fract(cell);
    vec2 cellId = floor(cell);

    float edgeX = min(cellFrac.x, 1.0 - cellFrac.x) * brickW;
    float edgeY = min(cellFrac.y, 1.0 - cellFrac.y) * brickH;
    float edge = min(edgeX, edgeY);
    float aa = max(fwidth(edge), 0.002);
    float brick = smoothstep(mortar - aa, mortar + aa, edge);
    float bevel = smoothstep(mortar + 0.012, mortar + 0.075, edge);

    float variation = hash21(cellId);
    vec3 brickColor = mix(uColor * 0.68, uColor * 1.22, variation);

    // Gentle darkening towards the ground and a brighter crown.
    float heightT = clamp(vLocal.z / max(uWallSize.y, 0.001) + 0.5, 0.0, 1.0);
    brickColor *= 0.78 + 0.38 * heightT;

    // Mortar seams are coloured separately and are more transparent.
    vec3 base = mix(uMortarColor, brickColor, brick);

    // Light trapped inside the translucent bricks.
    float pulse = 0.55 + 0.45 * sin(uTime * 1.7 + (cellId.x + cellId.y) * 1.9);
    vec3 glow = uGlowColor * brick * pulse * (0.30 + 0.28 * heightT);

    float diffuse = max(dot(normal, normalize(uLightDir)), 0.0) * uLightIntensity;
    vec3 color = base * (0.42 + 0.58 * diffuse) + glow;

    // View dependent rim, so the slab stays readable against the terrain.
    vec3 viewDir = normalize(uCameraPos - vWorldPos);
    float fresnel = pow(1.0 - abs(dot(normal, viewDir)), 2.4);
    color += uGlowColor * fresnel * 0.45;
    color += vec3(0.80, 0.94, 1.0) * bevel * 0.10;

    // Bricks are semi-transparent; mortar lets even more light through.
    float alpha = uAlpha * mix(0.34, 0.92, brick) + fresnel * 0.10;

    // Projectile damage: dark radial cracks centred on the impact points.
    // They are only drawn on vertical faces, not on the sloped top/bottom.
    float crackMask = 0.0;
    if (uCrackCount > 0 && abs(normal.y) < 0.5) {
        for (int i = 0; i < 5; i++) {
            if (i >= uCrackCount) break;
            vec2 d = vLocal.xy - uCracks[i];
            float r = length(d);
            float angle = atan(d.y, d.x);
            float spokes = pow(abs(cos(angle * 3.0 + float(i) * 0.9)), 8.0);
            float jag = 0.72 + 0.28 * sin(angle * 11.0 + float(i) * 1.7);
            float radial = 1.0 - smoothstep(0.22, 0.80, r);
            float core = 1.0 - smoothstep(0.0, 0.09, r);
            crackMask = max(crackMask,
                            clamp(spokes * radial * jag + core, 0.0, 1.0));
        }
    }
    if (crackMask > 0.0) {
        color = mix(color, vec3(0.015, 0.02, 0.03), crackMask * 0.92);
        alpha = mix(alpha, 0.98, crackMask * 0.85);
    }

    FragColor = vec4(color, clamp(alpha, 0.0, 1.0));
}
"""


WALL_AMMO_VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProjection;
void main() {
    gl_Position = uProjection * uView * uModel * vec4(aPos, 1.0);
}
"""

# The building projectile is a small glowing brick seed.
WALL_AMMO_FRAGMENT_SHADER_SRC = """
#version 330 core
out vec4 FragColor;
void main() {
    FragColor = vec4(0.48, 0.92, 1.0, 1.0);
}
"""
