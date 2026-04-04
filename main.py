import numpy as np
import torch
from core.habitability import HabitabilityCalculator
from core.physics_engine import OrbitSimulator
from core.stellar_evolution import StellarEvolution
from models.planet_vae import PlanetVAE
from viz.planet_maps_2d import plot_internal_structure
from viz.space_3d import render_cosmos

def main():
    print("🪐 STARTING RESEARCH-GRADE COSMOS SIMULATION 🪐")
    
    # --- PHASE 1: Stellar Birth ---
    star_mass = 1.5 # Solar masses
    star = StellarEvolution(initial_mass=star_mass)
    print(f"Simulating star evolution for {star_mass} M_sun...")
    
    # Fast-forward to Main Sequence
    while star.stage == "Nebula":
        star.update_lifecycle(time_step_myr=10)
    print(f"Star is now in: {star.stage} phase. Luminosity: {star.luminosity:.2e} W")

    # --- PHASE 2: Planet Generation (ML) ---
    vae = PlanetVAE()
    planet_params = vae.generate_planet() 
    # params: [Mass, Radius, Albedo, RotSpeed, CoreDens, AtmDepth]
    
    print("\nGenerating Artificial Planet via VAE...")
    p_mass = planet_params[0] * 5.97e24 # Scale to Earth mass
    p_radius = planet_params[1] * 6.37e6 # Scale to Earth radius
    
    # --- PHASE 3: Physics & Habitability ---
    hab_calc = HabitabilityCalculator()
    
    # Calculate science metrics
    temp = hab_calc.calculate_surface_temp(star.luminosity, 1.0, planet_params[2], planet_params[5])
    mag_moment, protected = hab_calc.calculate_magnetosphere(planet_params[3], p_radius, planet_params[4])
    score = hab_calc.evaluate_habitability(temp, protected)
    
    print(f"Results -> Temp: {temp:.2f}K | Protected: {protected} | Habitability: {score}/100")

    # --- PHASE 4: Orbital Simulation ---
    sim = OrbitSimulator()
    # Star + 1 Planet (Initial state: x,y,z, vx,vy,vz)
    masses = [star_mass * 1.989e30, p_mass]
    initial_state = np.array([0,0,0, 0,0,0, 1.496e11, 0, 0, 0, 29780, 0]) 
    
    t, y = sim.simulate_orbit(masses, initial_state, (0, 3.154e7 * 1)) # 1 year
    traj = y[6:].T # Extract planet trajectory
    
    # --- PHASE 5: Visualizations ---
    print("\nRendering internal mappings and 3D space...")
    plot_internal_structure("planet")
    render_cosmos([traj], star_color="yellow")

    # --- PHASE 6: The End ---
    print("\nSimulating Stellar Death...")
    star.age = 1e10 # Force age to limit
    star.update_lifecycle(1)
    print(f"Final State of Star: {star.stage}")

if __name__ == "__main__":
    main()