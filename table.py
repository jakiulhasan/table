import glfw
from OpenGL.GL import *
import pyrr
import numpy as np
import ctypes
import math

# -------- SHADERS --------
VERTEX_SHADER = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;

out vec3 FragPos;
out vec3 Normal;

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;

void main()
{
    FragPos = vec3(model * vec4(aPos, 1.0));
    Normal  = mat3(transpose(inverse(model))) * aNormal;
    gl_Position = projection * view * vec4(FragPos, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330 core
in vec3 FragPos;
in vec3 Normal;
out vec4 FragColor;

uniform vec3 lightPos;
uniform vec3 viewPos;

void main()
{
    vec3 lightColor = vec3(1.0);
    vec3 objectColor = vec3(0.8, 0.5, 0.3);

    vec3 norm = normalize(Normal);
    vec3 lightDir = normalize(lightPos - FragPos);

    // Ambient
    vec3 ambient = 0.2 * lightColor;

    // Diffuse
    float diff = max(dot(norm, lightDir), 0.0);
    vec3 diffuse = diff * lightColor;

    // Specular
    vec3 viewDir = normalize(viewPos - FragPos);
    vec3 reflectDir = reflect(-lightDir, norm);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32);
    vec3 specular = 0.5 * spec * lightColor;

    vec3 result = (ambient + diffuse + specular) * objectColor;
    FragColor = vec4(result, 1.0);
}
"""

LAMP_VERTEX = """
#version 330 core
layout (location = 0) in vec3 aPos;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
void main() {
    gl_Position = projection * view * model * vec4(aPos,1.0);
}
"""

LAMP_FRAGMENT = """
#version 330 core
out vec4 FragColor;
void main() {
    FragColor = vec4(1.0);
}
"""

# -------- CUBE DATA --------
vertices = np.array([
    -0.5,-0.5,-0.5, 0,0,-1,  0.5,-0.5,-0.5, 0,0,-1,  0.5,0.5,-0.5, 0,0,-1,
     0.5,0.5,-0.5, 0,0,-1, -0.5,0.5,-0.5, 0,0,-1, -0.5,-0.5,-0.5, 0,0,-1,
    -0.5,-0.5,0.5, 0,0,1,  0.5,-0.5,0.5, 0,0,1,  0.5,0.5,0.5, 0,0,1,
     0.5,0.5,0.5, 0,0,1, -0.5,0.5,0.5, 0,0,1, -0.5,-0.5,0.5, 0,0,1,
    -0.5,0.5,0.5,-1,0,0, -0.5,0.5,-0.5,-1,0,0, -0.5,-0.5,-0.5,-1,0,0,
    -0.5,-0.5,-0.5,-1,0,0, -0.5,-0.5,0.5,-1,0,0, -0.5,0.5,0.5,-1,0,0,
     0.5,0.5,0.5,1,0,0, 0.5,0.5,-0.5,1,0,0, 0.5,-0.5,-0.5,1,0,0,
     0.5,-0.5,-0.5,1,0,0, 0.5,-0.5,0.5,1,0,0, 0.5,0.5,0.5,1,0,0,
    -0.5,-0.5,-0.5,0,-1,0, 0.5,-0.5,-0.5,0,-1,0, 0.5,-0.5,0.5,0,-1,0,
     0.5,-0.5,0.5,0,-1,0, -0.5,-0.5,0.5,0,-1,0, -0.5,-0.5,-0.5,0,-1,0,
    -0.5,0.5,-0.5,0,1,0, 0.5,0.5,-0.5,0,1,0, 0.5,0.5,0.5,0,1,0,
     0.5,0.5,0.5,0,1,0, -0.5,0.5,0.5,0,1,0, -0.5,0.5,-0.5,0,1,0
], dtype=np.float32)

# -------- SHADER UTILS --------
def compile_shader(src, t):
    s = glCreateShader(t)
    glShaderSource(s, src)
    glCompileShader(s)
    # Check compilation
    success = glGetShaderiv(s, GL_COMPILE_STATUS)
    if not success:
        info = glGetShaderInfoLog(s)
        print(f"Shader compilation failed: {info}")
    return s

def create_program(vs, fs):
    p = glCreateProgram()
    vert_shader = compile_shader(vs, GL_VERTEX_SHADER)
    frag_shader = compile_shader(fs, GL_FRAGMENT_SHADER)
    glAttachShader(p, vert_shader)
    glAttachShader(p, frag_shader)
    glLinkProgram(p)
    # Check linking
    success = glGetProgramiv(p, GL_LINK_STATUS)
    if not success:
        info = glGetProgramInfoLog(p)
        print(f"Program linking failed: {info}")
    glDeleteShader(vert_shader)
    glDeleteShader(frag_shader)
    return p

# -------- MAIN --------
def main():
    if not glfw.init():
        return

    window = glfw.create_window(800,600,"Table + Lighting",None,None)
    if not window:
        glfw.terminate()
        return
        
    glfw.make_context_current(window)

    glEnable(GL_DEPTH_TEST)

    shader = create_program(VERTEX_SHADER, FRAGMENT_SHADER)
    lamp_shader = create_program(LAMP_VERTEX, LAMP_FRAGMENT)

    vbo = glGenBuffers(1)
    vao = glGenVertexArrays(1)

    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)

    glVertexAttribPointer(0,3,GL_FLOAT,False,24,ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(1,3,GL_FLOAT,False,24,ctypes.c_void_p(12))
    glEnableVertexAttribArray(1)

    light_pos = [2.0, 2.0, 2.0]  # Use Python list instead of glm.vec3
    view_pos = [4.0, 3.0, 6.0]   # View position

    while not glfw.window_should_close(window):
        glfw.poll_events()
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)

        # Create matrices using pyrr
        projection = pyrr.matrix44.create_perspective_projection_matrix(45.0, 800/600, 0.1, 100.0)
        view = pyrr.matrix44.create_look_at(
            pyrr.Vector3([4.0, 3.0, 6.0]),  # eye position
            pyrr.Vector3([0.0, 0.0, 0.0]),  # target
            pyrr.Vector3([0.0, 1.0, 0.0])   # up
        )

        # ----- TABLE -----
        glUseProgram(shader)
        glUniform3f(glGetUniformLocation(shader,"lightPos"), light_pos[0], light_pos[1], light_pos[2])
        glUniform3f(glGetUniformLocation(shader,"viewPos"), view_pos[0], view_pos[1], view_pos[2])

        glUniformMatrix4fv(glGetUniformLocation(shader,"view"), 1, GL_FALSE, view)
        glUniformMatrix4fv(glGetUniformLocation(shader,"projection"), 1, GL_FALSE, projection)

        # table top
        model = pyrr.matrix44.create_from_translation(pyrr.Vector3([0.0, 0.0, 0.0]))
        model = pyrr.matrix44.multiply(
            pyrr.matrix44.create_from_scale(pyrr.Vector3([3.0, 0.2, 2.0])),
            model
        )
        glUniformMatrix4fv(glGetUniformLocation(shader,"model"), 1, GL_FALSE, model)
        glDrawArrays(GL_TRIANGLES, 0, 36)

        # legs
        legs = [(1.2, -1.0, 0.8), (-1.2, -1.0, 0.8), (1.2, -1.0, -0.8), (-1.2, -1.0, -0.8)]
        for l in legs:
            model = pyrr.matrix44.create_from_translation(pyrr.Vector3(l))
            model = pyrr.matrix44.multiply(
                pyrr.matrix44.create_from_scale(pyrr.Vector3([0.2, 2.0, 0.2])),
                model
            )
            glUniformMatrix4fv(glGetUniformLocation(shader,"model"), 1, GL_FALSE, model)
            glDrawArrays(GL_TRIANGLES, 0, 36)

        # ----- LIGHT CUBE -----
        glUseProgram(lamp_shader)
        glUniformMatrix4fv(glGetUniformLocation(lamp_shader,"view"), 1, GL_FALSE, view)
        glUniformMatrix4fv(glGetUniformLocation(lamp_shader,"projection"), 1, GL_FALSE, projection)

        model = pyrr.matrix44.create_from_translation(pyrr.Vector3(light_pos))
        model = pyrr.matrix44.multiply(
            pyrr.matrix44.create_from_scale(pyrr.Vector3([0.2, 0.2, 0.2])),
            model
        )
        glUniformMatrix4fv(glGetUniformLocation(lamp_shader,"model"), 1, GL_FALSE, model)
        glDrawArrays(GL_TRIANGLES, 0, 36)

        glfw.swap_buffers(window)

    glfw.terminate()

if __name__ == "__main__":
    main()