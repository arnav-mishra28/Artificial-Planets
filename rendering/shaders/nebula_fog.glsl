#version 330
uniform float time;
out vec4 fragColor;

// Basic pseudo-random noise
float noise(vec2 p) {
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    // Use screen coordinates for the nebula effect
    vec2 uv = gl_FragCoord.xy / 1000.0;
    float n = noise(uv + time * 0.05);
    
    // Deep purple/blue volumetric feel
    vec3 nebulaColor = vec3(0.1, 0.0, 0.3) * n;
    fragColor = vec4(nebulaColor, n * 0.4);
}