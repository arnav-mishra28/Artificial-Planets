import moderngl
import pygame
import numpy as np
from OpenGL.GL import GL_DEPTH_TEST

class CosmosEngine:
    def __init__(self, width=1280, height=720):
        pygame.init()
        pygame.display.set_mode((width, height), pygame.OPENGL | pygame.DOUBLEBUF)
        self.ctx = moderngl.create_context()
        self.ctx.enable(GL_DEPTH_TEST)
        
        self.width = width
        self.height = height
        self.time = 0.0

        # 1. Create Geometry: Full-screen Quad for Nebula
        # 4 vertices (x, y, z)
        self.quad_vertices = np.array([
            -1.0,  1.0, 0.0,
            -1.0, -1.0, 0.0,
             1.0,  1.0, 0.0,
             1.0, -1.0, 0.0,
        ], dtype='f4')
        self.quad_vbo = self.ctx.buffer(self.quad_vertices)
        
        # 2. Create Geometry: Simple Sphere for Stars/Planets
        self.sphere_vertices = self.create_sphere(radius=0.2, rings=32, sectors=32)
        self.sphere_vbo = self.ctx.buffer(self.sphere_vertices)

        print("🚀 CosmosEngine Initialized: Geometry Loaded.")

    def create_sphere(self, radius, rings, sectors):
        """Generates vertices for a 3D sphere."""
        vertices = []
        for r in range(rings + 1):
            phi = np.pi * r / rings
            for s in range(sectors + 1):
                theta = 2 * np.pi * s / sectors
                x = radius * np.sin(phi) * np.cos(theta)
                y = radius * np.cos(phi)
                z = radius * np.sin(phi) * np.sin(theta)
                vertices.extend([x, y, z])
        return np.array(vertices, dtype='f4')

    def load_shader(self, vertex_path, fragment_path):
        try:
            with open(vertex_path, 'r') as f: v_code = f.read()
            with open(fragment_path, 'r') as f: f_code = f.read()
            return self.ctx.program(vertex_shader=v_code, fragment_shader=f_code)
        except Exception as e:
            print(f"⚠️ Shader Load Warning: {e}. Using fallback.")
            return self.ctx.program(
                vertex_shader="#version 330\nin vec3 in_pos; void main() { gl_Position = vec4(in_pos, 1.0); }",
                fragment_shader="#version 330\nout vec4 f_color; void main() { f_color = vec4(1,0,0,1); }"
            )

    def render_loop(self, diffusion_model, evolution_ai):
        print("🎬 Entering Cinematic Render Loop... (Close window to exit)")
        
        # Load Shaders
        star_prog = self.load_shader('rendering/shaders/star_vert.glsl', 'rendering/shaders/star_shader.glsl')
        nebula_prog = self.load_shader('rendering/shaders/star_vert.glsl', 'rendering/shaders/nebula_fog.glsl')

        # Create VAOs (Linking Geometry to Shaders)
        # Nebula VAO (using Quad)
        nebula_vao = self.ctx.vertex_array(nebula_prog, [(self.quad_vbo, '3f', 'in_pos')])
        
        # Star VAO (using Sphere)
        star_vao = self.ctx.vertex_array(star_prog, [(self.sphere_vbo, '3f', 'in_pos')])

        clock = pygame.time.Clock()
        running = True
        
        while running:
            self.time += 0.01
            self.ctx.clear(0.01, 0.01, 0.03) # Deep space black

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            # --- 1. DRAW NEBULA BACKGROUND ---
            if 'time' in nebula_prog:
                nebula_prog['time'].value = self.time
            nebula_vao.render(moderngl.TRIANGLE_STRIP)

            # --- 2. DRAW STAR / PLANETS ---
            # Sample AI for visual properties
            planet_data = diffusion_model.sample() 
            
            if 'time' in star_prog:
                star_prog['time'].value = self.time
            if 'temperature' in star_prog:
                # Map AI output to a realistic Kelvin temperature (3000K to 10000K)
                star_prog['temperature'].value = 3000.0 + (planet_data[0] * 7000.0)
            
            star_vao.render(moderngl.TRIANGLES)

            pygame.display.flip()
            clock.tick(60)

        pygame.quit()