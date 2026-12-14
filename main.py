"""Small GLSL effects demo: procedural bump mapping and toon shading.

Controls:
    1 - normal/bump mapping
    2 - toon shading
    SPACE - pause rotation
    Left mouse drag - orbit camera (pauses automatic rotation)
    Mouse wheel - zoom
    ESC - quit
"""

import math
import time
import ctypes

import numpy as np
import pygame
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader


VERTEX_SHADER = """#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec2 a_uv;
layout (location = 3) in vec3 a_tangent;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_projection;

out vec2 v_uv;
out vec3 v_world_pos;
out mat3 v_tbn;

void main() {
    vec3 n = normalize(mat3(u_model) * a_normal);
    vec3 t = normalize(mat3(u_model) * a_tangent);
    t = normalize(t - n * dot(t, n));
    vec3 b = normalize(cross(n, t));
    v_tbn = mat3(t, b, n);
    v_world_pos = vec3(u_model * vec4(a_position, 1.0));
    v_uv = a_uv;
    gl_Position = u_projection * u_view * vec4(v_world_pos, 1.0);
}
"""

FRAGMENT_SHADER = """#version 330 core
in vec2 v_uv;
in vec3 v_world_pos;
in mat3 v_tbn;

uniform sampler2D u_color_map;
uniform sampler2D u_height_map;
uniform vec3 u_camera;
uniform vec3 u_light;
uniform int u_effect;
uniform float u_time;

out vec4 out_color;

void main() {
    vec3 albedo = texture(u_color_map, v_uv).rgb;
    vec3 normal = normalize(v_tbn[2]);
    if (u_effect == 0) {
        // Central differences on a periodic map; relief only in bump mode.
        vec2 texel = 1.0 / vec2(textureSize(u_height_map, 0));
        float hx = (texture(u_height_map, v_uv + vec2(texel.x, 0.0)).r
                  - texture(u_height_map, v_uv - vec2(texel.x, 0.0)).r) / (2.0 * texel.x);
        float hy = (texture(u_height_map, v_uv + vec2(0.0, texel.y)).r
                  - texture(u_height_map, v_uv - vec2(0.0, texel.y)).r) / (2.0 * texel.y);
        const float bump_strength = 0.008;
        normal = normalize(v_tbn * vec3(-hx * bump_strength, -hy * bump_strength, 1.0));
    }
    vec3 light_dir = normalize(u_light - v_world_pos);
    vec3 view_dir = normalize(u_camera - v_world_pos);
    float diffuse = max(dot(normal, light_dir), 0.0);
    float specular = pow(max(dot(reflect(-light_dir, normal), view_dir), 0.0), 32.0);

    if (u_effect == 1) {
        // Three light levels with soft gradients between neighbouring bands.
        float band = 0.0;
        for (int i = 1; i < 3; ++i) {
            float threshold = float(i) / 3.0;
            band += smoothstep(threshold - 0.05, threshold + 0.05, diffuse) / 2.0;
        }
        vec3 toon = albedo * (0.18 + band * 0.9);
        out_color = vec4(toon + vec3(specular * 0.35), 1.0);
    } else {
        // Bump mapping: the procedural height map perturbs the tangent-space normal.
        vec3 color = albedo * (0.16 + diffuse * 0.92);
        out_color = vec4(color + vec3(specular * 0.65), 1.0);
    }
}
"""


def perspective(fov, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov) / 2.0)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]], dtype=np.float32)


def look_at(eye, target, up):
    z = np.array(eye, dtype=np.float32) - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([[*x, -np.dot(x, eye)], [*y, -np.dot(y, eye)],
                     [*z, -np.dot(z, eye)], [0, 0, 0, 1]], dtype=np.float32)


def rotation_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0],
                     [-s, 0, c, 0], [0, 0, 0, 1]], dtype=np.float32)


def bottle_mesh(segments=96):
    """Revolve a (height, radius) profile; retain UVs and tangent-space normals."""
    profile = np.array([
        (-1.20, .38), (-1.18, .43), (-1.13, .47), (-1.05, .48),
        (-.80, .48), (-.40, .48), (0, .48), (.25, .48),
        (.38, .47), (.49, .43), (.60, .36), (.71, .27),
        (.79, .21), (.86, .19), (1.02, .19),
        (1.06, .22), (1.15, .22), (1.20, .20),
    ], dtype=np.float32)
    # Arc length gives a stable vertical texture coordinate across the shoulders.
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
    slopes = np.gradient(profile[:, 1], profile[:, 0])
    data = []

    def vertex(row, column):
        y, radius = profile[row]
        theta = math.tau * column / segments
        s, c = math.sin(theta), math.cos(theta)
        normal = np.array([s, -slopes[row], c])
        normal /= np.linalg.norm(normal)
        return [radius*s, y, radius*c, *normal,
                column / segments, arc[row] / arc[-1], c, 0, -s]

    for row in range(len(profile) - 1):
        for column in range(segments):
            a, b = vertex(row, column), vertex(row, column + 1)
            c, d = vertex(row + 1, column + 1), vertex(row + 1, column)
            for point in (a, b, c, a, c, d):
                data.extend(point)

    # Close the bottom and top with separate flat normals (a capped bottle).
    for row, sign in ((0, -1), (-1, 1)):
        y, radius = profile[row]
        def cap_vertex(theta, r):
            x, z = r * math.sin(theta), r * math.cos(theta)
            return [x, y, z, 0, sign, 0,
                    .5 + x / (2*radius), .5 - sign*z / (2*radius), 1, 0, 0]
        for column in range(segments):
            a = cap_vertex(math.tau * column / segments, radius)
            b = cap_vertex(math.tau * (column + 1) / segments, radius)
            for point in (cap_vertex(0, 0), a if sign > 0 else b, b if sign > 0 else a):
                data.extend(point)
    return np.array(data, dtype=np.float32)


def height_pattern(u, v):
    # Integer cycle counts match both values and slopes at the UV seam.
    return 0.5 + 0.25 * np.sin(math.tau * 8 * u + 2 * np.sin(math.tau * 3 * v)) * np.cos(math.tau * 7 * v)


def procedural_texture(size, height=False):
    y, x = np.mgrid[0:size, 0:size]
    u, v = x / size, y / size
    if height:
        # Float storage prevents visible steps in the subtle normal perturbation.
        pixels = height_pattern(u, v).astype(np.float32)
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    else:
        checker = ((x // 32 + y // 32) % 2).astype(np.float32)
        base = np.array([0.18, 0.48, 0.82], dtype=np.float32)
        pixels = (base * (0.72 + checker[:, :, None] * 0.28) * 255).astype(np.uint8)
    texture = glGenTextures(1); glBindTexture(GL_TEXTURE_2D, texture)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB32F if height else GL_RGB,
                 size, size, 0, GL_RGB, GL_FLOAT if height else GL_UNSIGNED_BYTE, pixels)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glGenerateMipmap(GL_TEXTURE_2D)
    return texture


def main():
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    pygame.display.set_mode((960, 640), pygame.OPENGL | pygame.DOUBLEBUF)
    glViewport(0, 0, 960, 640)
    pygame.display.set_caption("GLSL Effects — 1: Bump Mapping  2: Toon Shading")
    glEnable(GL_DEPTH_TEST)
    program = compileProgram(compileShader(VERTEX_SHADER, GL_VERTEX_SHADER),
                             compileShader(FRAGMENT_SHADER, GL_FRAGMENT_SHADER))
    glUseProgram(program)
    vertices = bottle_mesh(); vao = glGenVertexArrays(1); vbo = glGenBuffers(1)
    glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
    stride = 11 * vertices.itemsize
    for index, count, offset in ((0, 3, 0), (1, 3, 3), (2, 2, 6), (3, 3, 8)):
        glEnableVertexAttribArray(index)
        glVertexAttribPointer(index, count, GL_FLOAT, False, stride,
                              ctypes.c_void_p(offset * vertices.itemsize))
    color_tex = procedural_texture(256); height_tex = procedural_texture(256, True)
    glUniform1i(glGetUniformLocation(program, 'u_color_map'), 0)
    glUniform1i(glGetUniformLocation(program, 'u_height_map'), 1)
    projection = perspective(45, 960 / 640, 0.1, 100)
    distance = math.sqrt(3.2**2 + 2.2**2 + 4.5**2)
    yaw = math.atan2(3.2, 4.5)
    pitch = math.asin(2.2 / distance)
    pitch_limit = math.radians(85)
    clock = pygame.time.Clock(); angle = 0.0; effect = 0; paused = False; running = True
    start = time.perf_counter()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT: running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE: running = False
                if event.key == pygame.K_1: effect = 0
                if event.key == pygame.K_2: effect = 1
                if event.key == pygame.K_SPACE: paused = not paused
            if event.type == pygame.MOUSEWHEEL:
                # Limit distance so the camera stays outside the bottle.
                steps = max(-20, min(20, event.y))
                distance = max(1.8, min(20.0, distance * 0.9**steps))
            if event.type == pygame.MOUSEMOTION and event.buttons[0]:
                yaw = (yaw - event.rel[0] * 0.008) % math.tau
                pitch = max(-pitch_limit, min(pitch_limit, pitch + event.rel[1] * 0.008))
                paused = True
        if not paused: angle += clock.get_time() / 1000.0 * 0.8
        camera = np.array([
            distance * math.cos(pitch) * math.sin(yaw),
            distance * math.sin(pitch),
            distance * math.cos(pitch) * math.cos(yaw),
        ], dtype=np.float32)
        view = look_at(camera, np.zeros(3), np.array([0, 1, 0], dtype=np.float32))
        glClearColor(0.025, 0.035, 0.07, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glUseProgram(program); glBindVertexArray(vao)
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, color_tex)
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, height_tex)
        glUniformMatrix4fv(glGetUniformLocation(program, 'u_model'), 1, GL_FALSE, rotation_y(angle).T)
        glUniformMatrix4fv(glGetUniformLocation(program, 'u_view'), 1, GL_FALSE, view.T)
        glUniformMatrix4fv(glGetUniformLocation(program, 'u_projection'), 1, GL_FALSE, projection.T)
        glUniform3f(glGetUniformLocation(program, 'u_camera'), *camera)
        glUniform3f(glGetUniformLocation(program, 'u_light'), 2.5, 3.5, 3.0)
        glUniform1i(glGetUniformLocation(program, 'u_effect'), effect)
        glUniform1f(glGetUniformLocation(program, 'u_time'), time.perf_counter() - start)
        glDrawArrays(GL_TRIANGLES, 0, len(vertices) // 11)
        pygame.display.flip(); clock.tick(60)
    pygame.quit()


if __name__ == '__main__':
    main()
