#version 330
in vec3 in_pos;
void main() {
    // We simply pass the position of the sphere vertices to the GPU
    gl_Position = vec4(in_pos, 1.0);
}