import glfw
from OpenGL.GL import *
import numpy as np
import glm
import ctypes
import math

# ---------- WINDOW ----------
WIDTH, HEIGHT = 800, 600

# ---------- CAMERA ----------
camera_pos = glm.vec3(0.0, 1.5, 5.0)
camera_front = glm.vec3(0.0, 0.0, -1.0)
camera_up = glm.vec3(0.0, 1.0, 0.0)

yaw = -90.0
pitch = 0.0
lastX, lastY = WIDTH / 2, HEIGHT / 2
first_mouse = True

speed = 0.05
orbit_mode = False
angle = 0.0

# ---------- SHADERS ----------
VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330 core
out vec4 FragColor;

void main()
{
    FragColor = vec4(0.6, 0.3, 0.1, 1.0); // wood color
}
"""

# ---------- SHADER COMPILE ----------
def compile_shader(source, type):
    shader = glCreateShader(type)
    glShaderSource(shader, source)
    glCompileShader(shader)
    return shader

def create_shader():
    vs = compile_shader(VERTEX_SHADER, GL_VERTEX_SHADER)
    fs = compile_shader(FRAGMENT_SHADER, GL_FRAGMENT_SHADER)

    program = glCreateProgram()
    glAttachShader(program, vs)
    glAttachShader(program, fs)
    glLinkProgram(program)

    glDeleteShader(vs)
    glDeleteShader(fs)

    return program

# ---------- CUBE ----------
vertices = [
    # positions
    -0.5,-0.5,-0.5,  0.5,-0.5,-0.5,  0.5,0.5,-0.5,
     0.5,0.5,-0.5,  -0.5,0.5,-0.5, -0.5,-0.5,-0.5,

    -0.5,-0.5,0.5,   0.5,-0.5,0.5,   0.5,0.5,0.5,
     0.5,0.5,0.5,   -0.5,0.5,0.5,  -0.5,-0.5,0.5,

    -0.5,0.5,0.5,  -0.5,0.5,-0.5, -0.5,-0.5,-0.5,
    -0.5,-0.5,-0.5,-0.5,-0.5,0.5, -0.5,0.5,0.5,

     0.5,0.5,0.5,   0.5,0.5,-0.5,  0.5,-0.5,-0.5,
     0.5,-0.5,-0.5, 0.5,-0.5,0.5,  0.5,0.5,0.5,

    -0.5,-0.5,-0.5, 0.5,-0.5,-0.5, 0.5,-0.5,0.5,
     0.5,-0.5,0.5, -0.5,-0.5,0.5, -0.5,-0.5,-0.5,

    -0.5,0.5,-0.5,  0.5,0.5,-0.5,  0.5,0.5,0.5,
     0.5,0.5,0.5,  -0.5,0.5,0.5, -0.5,0.5,-0.5
]

vertices = np.array(vertices, dtype=np.float32)

# ---------- INPUT ----------
def process_input(window):
    global camera_pos

    if glfw.get_key(window, glfw.KEY_W) == glfw.PRESS:
        camera_pos += speed * camera_front
    if glfw.get_key(window, glfw.KEY_S) == glfw.PRESS:
        camera_pos -= speed * camera_front
    if glfw.get_key(window, glfw.KEY_A) == glfw.PRESS:
        camera_pos -= glm.normalize(glm.cross(camera_front, camera_up)) * speed
    if glfw.get_key(window, glfw.KEY_D) == glfw.PRESS:
        camera_pos += glm.normalize(glm.cross(camera_front, camera_up)) * speed

def mouse_callback(window, xpos, ypos):
    global yaw, pitch, lastX, lastY, first_mouse, camera_front

    if first_mouse:
        lastX, lastY = xpos, ypos
        first_mouse = False

    xoffset = xpos - lastX
    yoffset = lastY - ypos
    lastX, lastY = xpos, ypos

    sensitivity = 0.1
    xoffset *= sensitivity
    yoffset *= sensitivity

    yaw += xoffset
    pitch += yoffset

    pitch = max(-89.0, min(89.0, pitch))

    front = glm.vec3()
    front.x = math.cos(glm.radians(yaw)) * math.cos(glm.radians(pitch))
    front.y = math.sin(glm.radians(pitch))
    front.z = math.sin(glm.radians(yaw)) * math.cos(glm.radians(pitch))

    camera_front = glm.normalize(front)

def key_callback(window, key, scancode, action, mods):
    global orbit_mode
    if key == glfw.KEY_C and action == glfw.PRESS:
        orbit_mode = not orbit_mode

# ---------- MAIN ----------
def main():
    global angle, camera_pos

    if not glfw.init():
        return

    window = glfw.create_window(WIDTH, HEIGHT, "3D Table", None, None)
    glfw.make_context_current(window)

    glfw.set_cursor_pos_callback(window, mouse_callback)
    glfw.set_key_callback(window, key_callback)
    glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)

    shader = create_shader()

    VAO = glGenVertexArrays(1)
    VBO = glGenBuffers(1)

    glBindVertexArray(VAO)
    glBindBuffer(GL_ARRAY_BUFFER, VBO)
    glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)

    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * vertices.itemsize, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)

    glEnable(GL_DEPTH_TEST)

    while not glfw.window_should_close(window):
        process_input(window)

        glClearColor(0, 0, 0, 1)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glUseProgram(shader)

        # Projection
        projection = glm.perspective(glm.radians(45), WIDTH/HEIGHT, 0.1, 100)

        # Camera mode
        if orbit_mode:
            angle += 0.01
            camera_pos = glm.vec3(5*math.sin(angle), 2, 5*math.cos(angle))

        view = glm.lookAt(camera_pos, glm.vec3(0,0,0), camera_up)

        # Send matrices
        glUniformMatrix4fv(glGetUniformLocation(shader, "view"), 1, GL_FALSE, glm.value_ptr(view))
        glUniformMatrix4fv(glGetUniformLocation(shader, "projection"), 1, GL_FALSE, glm.value_ptr(projection))

        glBindVertexArray(VAO)

        # ---------- TABLE TOP ----------
        model = glm.mat4(1)
        model = glm.scale(model, glm.vec3(3, 0.2, 2))
        glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm.value_ptr(model))
        glDrawArrays(GL_TRIANGLES, 0, 36)

        # ---------- TABLE LEGS ----------
        for x in [-1.2, 1.2]:
            for z in [-0.8, 0.8]:
                model = glm.mat4(1)
                model = glm.translate(model, glm.vec3(x, -1, z))
                model = glm.scale(model, glm.vec3(0.2, 2, 0.2))
                glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm.value_ptr(model))
                glDrawArrays(GL_TRIANGLES, 0, 36)

        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.terminate()

if __name__ == "__main__":
    main()