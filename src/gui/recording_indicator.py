"""Small on-screen recording indicator."""

import ctypes

import numpy
from OpenGL.GL import *

from shaders.shader import Shader

CIRCLE_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec2 aPos;
uniform vec2 uOffset;
uniform vec2 uScale;
uniform vec2 uScreenSize;
out vec2 vCirclePos;
void main() {
    vec2 pos = aPos * uScale + uOffset;
    vec2 ndc = pos / uScreenSize * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    vCirclePos = aPos * 2.0;
}
"""

CIRCLE_FRAGMENT_SHADER = """
#version 330 core
in vec2 vCirclePos;
uniform vec4 uColor;
out vec4 FragColor;
void main() {
    float dist = length(vCirclePos);
    float aa = fwidth(dist);
    float alpha = 1.0 - smoothstep(1.0 - aa, 1.0, dist);
    FragColor = vec4(uColor.rgb, uColor.a * alpha);
}
"""


class RecordingIndicator:
    """Draw a semi-transparent red dot while video recording is active."""

    def __init__(self, screen_width, screen_height, radius=7.0, margin=16.0):
        self.width = screen_width
        self.height = screen_height
        self.radius = radius
        self.margin = margin

        self.shader = Shader(CIRCLE_VERTEX_SHADER, CIRCLE_FRAGMENT_SHADER)
        self.u_screen_size = self.shader.getUniformLocation("uScreenSize")
        self.u_offset = self.shader.getUniformLocation("uOffset")
        self.u_scale = self.shader.getUniformLocation("uScale")
        self.u_color = self.shader.getUniformLocation("uColor")

        vertices = numpy.array([
            -0.5, -0.5,
             0.5, -0.5,
             0.5,  0.5,
            -0.5,  0.5,
        ], dtype=numpy.float32)

        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glBindVertexArray(0)

    def resize(self, width, height):
        self.width = width
        self.height = height

    def draw(self, active):
        if not active:
            return

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        self.shader.use()
        glUniform2f(self.u_screen_size, self.width, self.height)
        # Bottom-origin position: lower-left corner with a small margin.
        center = self.margin + self.radius
        glUniform2f(self.u_offset, center, center)
        glUniform2f(self.u_scale, self.radius * 2.0, self.radius * 2.0)
        glUniform4f(self.u_color, 1.0, 0.0, 0.0, 0.5)

        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4)
        glBindVertexArray(0)

        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
