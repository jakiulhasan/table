import glfw
from OpenGL.GL import *
import glm
import numpy as np
import ctypes
import math

# ---------- SHADERS ----------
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

uniform bool useAmbient;
uniform bool useDiffuse;
uniform bool useSpecular;

void main()
{
    vec3 lightColor = vec3(1.0);
    vec3 objectColor = vec3(0.8, 0.5, 0.3);

    vec3 norm = normalize(Normal);
    vec3 lightDir = normalize(lightPos - FragPos);

    vec3 ambient = 0.2 * lightColor;

    float diff = max(dot(norm, lightDir), 0.0);
    vec3 diffuse = diff * lightColor;

    vec3 viewDir = normalize(viewPos - FragPos);
    vec3 reflectDir = reflect(-lightDir, norm);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32);
    vec3 specular = 0.5 * spec * lightColor;

    vec3 result = vec3(0.0);

    if(useAmbient)  result += ambient;
    if(useDiffuse)  result += diffuse;
    if(useSpecular) result += specular;

    FragColor = vec4(result * objectColor, 1.0);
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

# ---------- CUBE DATA ----------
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

# ---------- CAMERA ----------
camera_pos = glm.vec3(4,3,6)
camera_front = glm.vec3(0,0,-1)
camera_up = glm.vec3(0,1,0)

yaw, pitch = -90, 0
lastX, lastY = 400,300
first_mouse = True
fov = 45

# ---------- LIGHT ----------
light_pos = glm.vec3(2,2,2)
light_orbit = False

useAmbient = True
useDiffuse = True
useSpecular = True

# ---------- INPUT ----------
def mouse_callback(window, xpos, ypos):
    global yaw,pitch,lastX,lastY,first_mouse,camera_front

    if first_mouse:
        lastX,lastY = xpos,ypos
        first_mouse=False

    xoffset = xpos - lastX
    yoffset = lastY - ypos
    lastX,lastY = xpos,ypos

    sens = 0.1
    xoffset *= sens
    yoffset *= sens

    yaw += xoffset
    pitch += yoffset

    pitch = max(-89,min(89,pitch))

    front = glm.vec3(
        math.cos(math.radians(yaw))*math.cos(math.radians(pitch)),
        math.sin(math.radians(pitch)),
        math.sin(math.radians(yaw))*math.cos(math.radians(pitch))
    )
    camera_front = glm.normalize(front)

def scroll_callback(window,x,y):
    global fov
    fov -= y
    fov = max(10,min(90,fov))

# ---------- MAIN ----------
def main():
    global camera_pos, light_pos, light_orbit
    global useAmbient,useDiffuse,useSpecular

    glfw.init()
    window = glfw.create_window(800,600,"FINAL CG PROJECT",None,None)
    glfw.make_context_current(window)

    glfw.set_cursor_pos_callback(window, mouse_callback)
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)

    glEnable(GL_DEPTH_TEST)

    def shader(vs,fs):
        p=glCreateProgram()
        v=glCreateShader(GL_VERTEX_SHADER)
        glShaderSource(v,vs); glCompileShader(v)
        f=glCreateShader(GL_FRAGMENT_SHADER)
        glShaderSource(f,fs); glCompileShader(f)
        glAttachShader(p,v); glAttachShader(p,f)
        glLinkProgram(p)
        return p

    prog = shader(VERTEX_SHADER,FRAGMENT_SHADER)
    lamp = shader(LAMP_VERTEX,LAMP_FRAGMENT)

    vao = glGenVertexArrays(1)
    vbo = glGenBuffers(1)

    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER,vbo)
    glBufferData(GL_ARRAY_BUFFER,vertices.nbytes,vertices,GL_STATIC_DRAW)

    glVertexAttribPointer(0,3,GL_FLOAT,False,24,ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(1,3,GL_FLOAT,False,24,ctypes.c_void_p(12))
    glEnableVertexAttribArray(1)

    while not glfw.window_should_close(window):
        glfw.poll_events()

        speed = 0.05
        if glfw.get_key(window,glfw.KEY_W)==glfw.PRESS: camera_pos += speed*camera_front
        if glfw.get_key(window,glfw.KEY_S)==glfw.PRESS: camera_pos -= speed*camera_front
        if glfw.get_key(window,glfw.KEY_A)==glfw.PRESS: camera_pos -= glm.normalize(glm.cross(camera_front,camera_up))*speed
        if glfw.get_key(window,glfw.KEY_D)==glfw.PRESS: camera_pos += glm.normalize(glm.cross(camera_front,camera_up))*speed

        # LIGHT CONTROL
        if glfw.get_key(window,glfw.KEY_UP)==glfw.PRESS: light_pos.z -= 0.05
        if glfw.get_key(window,glfw.KEY_DOWN)==glfw.PRESS: light_pos.z += 0.05
        if glfw.get_key(window,glfw.KEY_LEFT)==glfw.PRESS: light_pos.x -= 0.05
        if glfw.get_key(window,glfw.KEY_RIGHT)==glfw.PRESS: light_pos.x += 0.05

        if glfw.get_key(window,glfw.KEY_L)==glfw.PRESS:
            light_orbit = not light_orbit

        if glfw.get_key(window,glfw.KEY_1)==glfw.PRESS: useAmbient = not useAmbient
        if glfw.get_key(window,glfw.KEY_2)==glfw.PRESS: useDiffuse = not useDiffuse
        if glfw.get_key(window,glfw.KEY_3)==glfw.PRESS: useSpecular = not useSpecular

        if light_orbit:
            t = glfw.get_time()
            light_pos.x = math.cos(t)*3
            light_pos.z = math.sin(t)*3

        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT)

        projection = glm.perspective(glm.radians(fov),800/600,0.1,100)
        view = glm.lookAt(camera_pos,camera_pos+camera_front,camera_up)

        glUseProgram(prog)
        glUniform3f(glGetUniformLocation(prog,"lightPos"),light_pos.x,light_pos.y,light_pos.z)
        glUniform3f(glGetUniformLocation(prog,"viewPos"),camera_pos.x,camera_pos.y,camera_pos.z)
        glUniform1i(glGetUniformLocation(prog,"useAmbient"),useAmbient)
        glUniform1i(glGetUniformLocation(prog,"useDiffuse"),useDiffuse)
        glUniform1i(glGetUniformLocation(prog,"useSpecular"),useSpecular)

        glUniformMatrix4fv(glGetUniformLocation(prog,"view"),1,False,glm.value_ptr(view))
        glUniformMatrix4fv(glGetUniformLocation(prog,"projection"),1,False,glm.value_ptr(projection))

        # TABLE TOP
        model = glm.scale(glm.translate(glm.mat4(1), glm.vec3(0,0,0)), glm.vec3(3,0.2,2))
        glUniformMatrix4fv(glGetUniformLocation(prog,"model"),1,False,glm.value_ptr(model))
        glDrawArrays(GL_TRIANGLES,0,36)

        # LEGS
        legs = [(1.2,-1,0.8),(-1.2,-1,0.8),(1.2,-1,-0.8),(-1.2,-1,-0.8)]
        for l in legs:
            model = glm.scale(glm.translate(glm.mat4(1), glm.vec3(l)), glm.vec3(0.2,2,0.2))
            glUniformMatrix4fv(glGetUniformLocation(prog,"model"),1,False,glm.value_ptr(model))
            glDrawArrays(GL_TRIANGLES,0,36)

        # LIGHT CUBE
        glUseProgram(lamp)
        glUniformMatrix4fv(glGetUniformLocation(lamp,"view"),1,False,glm.value_ptr(view))
        glUniformMatrix4fv(glGetUniformLocation(lamp,"projection"),1,False,glm.value_ptr(projection))
        model = glm.scale(glm.translate(glm.mat4(1), light_pos), glm.vec3(0.2))
        glUniformMatrix4fv(glGetUniformLocation(lamp,"model"),1,False,glm.value_ptr(model))
        glDrawArrays(GL_TRIANGLES,0,36)

        glfw.swap_buffers(window)

    glfw.terminate()

if __name__ == "__main__":
    main()