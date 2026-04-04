#version 330
uniform float temperature;
uniform float time;
out vec4 fragColor;

vec3 temperatureToRGB(float temp) {
    float t = temp / 100.0;
    float r = 0.0, g = 0.0, b = 0.0;
    if (t <= 66.0) {
        r = 255.0;
        g = 99.0 * (1.0 - exp(-0.04 * pow(t - 10.0, 2.0)));
        b = 0.0;
    } else {
        r = 255.0 * (1.0 - 0.00001 * pow(t - 66.0, 2.0));
        g = 255.0;
        b = 255.0 * (1.0 - 0.00001 * pow(t - 120.0, 2.0));
    }
    return vec3(r, g, b) / 255.0;
}

void main() {
    vec3 color = temperatureToRGB(temperature);
    float flicker = sin(time * 5.0) * 0.05 + 0.95;
    fragColor = vec4(color * flicker, 1.0);
}