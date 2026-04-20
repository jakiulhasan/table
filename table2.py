import glfw
from OpenGL.GL import *
import numpy as np
import ctypes
import math

# Try to import PyGLM, fall back to manual matrix operations if not available
try:
    import glm
    USE_GLM = True
except ImportError:
    USE_GLM = False
    print("PyGLM not found. Installing with: pip install PyGLM")
    print("Using fallback matrices...")
    # Simple vec3 class as fallback
    class vec3:
        def __init__(self, x=0, y=0, z=0):
            self.x = x
            self.y = y
            self.z = z
        
        def __add__(self, other):
            return vec3(self.x + other.x, self.y + other.y, self.z + other.z)
        
        def __sub__(self, other):
            return vec3(self.x - other.x, self.y - other.y, self.z - other.z)
        
        def __mul__(self, scalar):
            return vec3(self.x * scalar, self.y * scalar, self.z * scalar)
        
        def __truediv__(self, scalar):
            return vec3(self.x / scalar, self.y / scalar, self.z / scalar)
    
    class mat4:
        @staticmethod
        def identity():
            return np.eye(4, dtype=np.float32)
    
    glm = type('glm', (), {})()
    glm.vec3 = vec3
    glm.mat4 = mat4
    glm.perspective = lambda fov, aspect, near, far: create_perspective_matrix(fov, aspect, near, far)
    glm.lookAt = lambda camera_pos, camera_target, up: create_lookat_matrix(camera_pos, camera_target, up)
    glm.translate = lambda m, v: create_translation_matrix(m, v)
    glm.scale = lambda m, v: create_scale_matrix(m, v)
    glm.radians = math.radians
    glm.value_ptr = lambda m: m.astype(np.float32) if isinstance(m, np.ndarray) else m
    glm.normalize = lambda v: normalize_vec(v)
    glm.cross = lambda a, b: cross_product(a, b)

def create_perspective_matrix(fov, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov) / 2.0)
    return np.array([
        [f/aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far+near)/(near-far), -1],
        [0, 0, (2*far*near)/(near-far), 0]
    ], dtype=np.float32)

def create_lookat_matrix(camera_pos, camera_target, up):
    z_axis = normalize_vec(vec3(camera_pos.x - camera_target.x, 
                                 camera_pos.y - camera_target.y, 
                                 camera_pos.z - camera_target.z))
    x_axis = normalize_vec(cross_product(up, z_axis))
    y_axis = cross_product(z_axis, x_axis)
    
    return np.array([
        [x_axis.x, x_axis.y, x_axis.z, -dot_product(x_axis, camera_pos)],
        [y_axis.x, y_axis.y, y_axis.z, -dot_product(y_axis, camera_pos)],
        [z_axis.x, z_axis.y, z_axis.z, -dot_product(z_axis, camera_pos)],
        [0, 0, 0, 1]
    ], dtype=np.float32)

def create_translation_matrix(m, v):
    result = m.copy()
    result[0,3] = v.x
    result[1,3] = v.y
    result[2,3] = v.z
    return result

def create_scale_matrix(m, v):
    result = m.copy()
    result[0,0] *= v.x
    result[1,1] *= v.y
    result[2,2] *= v.z
    return result

def normalize_vec(v):
    length = math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)
    if length == 0:
        return vec3(0,0,0)
    return vec3(v.x/length, v.y/length, v.z/length)

def cross_product(a, b):
    return vec3(a.y*b.z - a.z*b.y,
                a.z*b.x - a.x*b.z,
                a.x*b.y - a.y*b.x)

def dot_product(a, b):
    return a.x*b.x + a.y*b.y + a.z*b.z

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
if USE_GLM:
    camera_pos = glm.vec3(4,3,6)
    camera_front = glm.vec3(0,0,-1)
    camera_up = glm.vec3(0,1,0)
else:
    camera_pos = vec3(4,3,6)
    camera_front = vec3(0,0,-1)
    camera_up = vec3(0,1,0)

yaw, pitch = -90, 0
lastX, lastY = 400,300
first_mouse = True
fov = 45

# ---------- LIGHT ----------
if USE_GLM:
    light_pos = glm.vec3(2,2,2)
else:
    light_pos = vec3(2,2,2)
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

    front_x = math.cos(math.radians(yaw))*math.cos(math.radians(pitch))
    front_y = math.sin(math.radians(pitch))
    front_z = math.sin(math.radians(yaw))*math.cos(math.radians(pitch))
    
    if USE_GLM:
        camera_front = glm.normalize(glm.vec3(front_x, front_y, front_z))
    else:
        camera_front = normalize_vec(vec3(front_x, front_y, front_z))

def scroll_callback(window,x,y):
    global fov
    fov -= y
    fov = max(10,min(90,fov))

# ---------- MAIN ----------
def main():
    global camera_pos, light_pos, light_orbit
    global useAmbient,useDiffuse,useSpecular

    if not glfw.init():
        return

    window = glfw.create_window(800,600,"FINAL CG PROJECT",None,None)
    if not window:
        glfw.terminate()
        return

    glfw.make_context_current(window)

    glfw.set_cursor_pos_callback(window, mouse_callback)
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)

    glEnable(GL_DEPTH_TEST)

    def shader(vs,fs):
        p=glCreateProgram()
        v=glCreateShader(GL_VERTEX_SHADER)
        glShaderSource(v,vs); glCompileShader(v)
        
        # Check vertex shader compilation
        success = glGetShaderiv(v, GL_COMPILE_STATUS)
        if not success:
            info = glGetShaderInfoLog(v)
            print(f"Vertex shader compilation error: {info}")
            return None
            
        f=glCreateShader(GL_FRAGMENT_SHADER)
        glShaderSource(f,fs); glCompileShader(f)
        
        # Check fragment shader compilation
        success = glGetShaderiv(f, GL_COMPILE_STATUS)
        if not success:
            info = glGetShaderInfoLog(f)
            print(f"Fragment shader compilation error: {info}")
            return None
            
        glAttachShader(p,v); glAttachShader(p,f)
        glLinkProgram(p)
        
        # Check program linking
        success = glGetProgramiv(p, GL_LINK_STATUS)
        if not success:
            info = glGetProgramInfoLog(p)
            print(f"Program linking error: {info}")
            return None
            
        glDeleteShader(v)
        glDeleteShader(f)
        return p

    prog = shader(VERTEX_SHADER,FRAGMENT_SHADER)
    lamp = shader(LAMP_VERTEX,LAMP_FRAGMENT)
    
    if not prog or not lamp:
        glfw.terminate()
        return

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
        if glfw.get_key(window,glfw.KEY_W)==glfw.PRESS: 
            if USE_GLM:
                camera_pos += speed*camera_front
            else:
                camera_pos.x += speed*camera_front.x
                camera_pos.y += speed*camera_front.y
                camera_pos.z += speed*camera_front.z
        if glfw.get_key(window,glfw.KEY_S)==glfw.PRESS: 
            if USE_GLM:
                camera_pos -= speed*camera_front
            else:
                camera_pos.x -= speed*camera_front.x
                camera_pos.y -= speed*camera_front.y
                camera_pos.z -= speed*camera_front.z
        if glfw.get_key(window,glfw.KEY_A)==glfw.PRESS:
            if USE_GLM:
                camera_pos -= glm.normalize(glm.cross(camera_front,camera_up))*speed
            else:
                cross = cross_product(camera_front, camera_up)
                norm = normalize_vec(cross)
                camera_pos.x -= norm.x * speed
                camera_pos.y -= norm.y * speed
                camera_pos.z -= norm.z * speed
        if glfw.get_key(window,glfw.KEY_D)==glfw.PRESS:
            if USE_GLM:
                camera_pos += glm.normalize(glm.cross(camera_front,camera_up))*speed
            else:
                cross = cross_product(camera_front, camera_up)
                norm = normalize_vec(cross)
                camera_pos.x += norm.x * speed
                camera_pos.y += norm.y * speed
                camera_pos.z += norm.z * speed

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

        if USE_GLM:
            projection = glm.perspective(glm.radians(fov),800/600,0.1,100)
            view = glm.lookAt(camera_pos,camera_pos+camera_front,camera_up)
        else:
            projection = create_perspective_matrix(fov,800/600,0.1,100)
            target = vec3(camera_pos.x + camera_front.x,
                         camera_pos.y + camera_front.y,
                         camera_pos.z + camera_front.z)
            view = create_lookat_matrix(camera_pos, target, camera_up)

        glUseProgram(prog)
        glUniform3f(glGetUniformLocation(prog,"lightPos"),light_pos.x,light_pos.y,light_pos.z)
        glUniform3f(glGetUniformLocation(prog,"viewPos"),camera_pos.x,camera_pos.y,camera_pos.z)
        glUniform1i(glGetUniformLocation(prog,"useAmbient"),useAmbient)
        glUniform1i(glGetUniformLocation(prog,"useDiffuse"),useDiffuse)
        glUniform1i(glGetUniformLocation(prog,"useSpecular"),useSpecular)

        if USE_GLM:
            glUniformMatrix4fv(glGetUniformLocation(prog,"view"),1,False,glm.value_ptr(view))
            glUniformMatrix4fv(glGetUniformLocation(prog,"projection"),1,False,glm.value_ptr(projection))
        else:
            glUniformMatrix4fv(glGetUniformLocation(prog,"view"),1,False,view.flatten())
            glUniformMatrix4fv(glGetUniformLocation(prog,"projection"),1,False,projection.flatten())

        # TABLE TOP
        if USE_GLM:
            model = glm.scale(glm.translate(glm.mat4(1), glm.vec3(0,0,0)), glm.vec3(3,0.2,2))
            glUniformMatrix4fv(glGetUniformLocation(prog,"model"),1,False,glm.value_ptr(model))
        else:
            model = np.eye(4, dtype=np.float32)
            model = create_translation_matrix(model, vec3(0,0,0))
            model = create_scale_matrix(model, vec3(3,0.2,2))
            glUniformMatrix4fv(glGetUniformLocation(prog,"model"),1,False,model.flatten())
        glDrawArrays(GL_TRIANGLES,0,36)

        # LEGS
        legs = [(1.2,-1,0.8),(-1.2,-1,0.8),(1.2,-1,-0.8),(-1.2,-1,-0.8)]
        for l in legs:
            if USE_GLM:
                model = glm.scale(glm.translate(glm.mat4(1), glm.vec3(l)), glm.vec3(0.2,2,0.2))
                glUniformMatrix4fv(glGetUniformLocation(prog,"model"),1,False,glm.value_ptr(model))
            else:
                model = np.eye(4, dtype=np.float32)
                model = create_translation_matrix(model, vec3(l[0], l[1], l[2]))
                model = create_scale_matrix(model, vec3(0.2,2,0.2))
                glUniformMatrix4fv(glGetUniformLocation(prog,"model"),1,False,model.flatten())
            glDrawArrays(GL_TRIANGLES,0,36)

        # LIGHT CUBE
        glUseProgram(lamp)
        if USE_GLM:
            glUniformMatrix4fv(glGetUniformLocation(lamp,"view"),1,False,glm.value_ptr(view))
            glUniformMatrix4fv(glGetUniformLocation(lamp,"projection"),1,False,glm.value_ptr(projection))
            model = glm.scale(glm.translate(glm.mat4(1), light_pos), glm.vec3(0.2))
            glUniformMatrix4fv(glGetUniformLocation(lamp,"model"),1,False,glm.value_ptr(model))
        else:
            glUniformMatrix4fv(glGetUniformLocation(lamp,"view"),1,False,view.flatten())
            glUniformMatrix4fv(glGetUniformLocation(lamp,"projection"),1,False,projection.flatten())
            model = np.eye(4, dtype=np.float32)
            model = create_translation_matrix(model, light_pos)
            model = create_scale_matrix(model, vec3(0.2,0.2,0.2))
            glUniformMatrix4fv(glGetUniformLocation(lamp,"model"),1,False,model.flatten())
        glDrawArrays(GL_TRIANGLES,0,36)

        glfw.swap_buffers(window)

    glfw.terminate()

if __name__ == "__main__":
    # Install PyGLM if needed
    if not USE_GLM:
        print("\n" + "="*50)
        print("PyGLM not found. For better performance, install it with:")
        print("pip install PyGLM")
        print("="*50 + "\n")
    main()