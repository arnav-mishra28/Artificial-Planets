import numpy as np

class HabitabilityCalculator:
    def __init__(self):
        # Physical Constants
        self.STEFAN_BOLTZMANN = 5.670374419e-8  # W/(m^2 K^4)
        self.SOLAR_LUMINOSITY = 3.828e26        # Watts (Sun's energy output)
        self.AU = 1.496e11                     # 1 Astronomical Unit in meters

    def calculate_magnetosphere(self, rotation_speed, core_radius, core_density):
        """
        Calculates the Magnetic Moment (M).
        A planet needs a strong magnetic field to prevent atmospheric stripping.
        """
        # Simplified Dynamo Theory: M is proportional to density, rotation, and radius
        # In a real research paper, this would involve the Rossby number.
        magnetic_moment = core_density * rotation_speed * (core_radius**3)
        
        # Threshold for 'Strong' protection (normalized for Earth-like)
        is_protected = magnetic_moment > 1e15 
        return magnetic_moment, is_protected

    def calculate_surface_temp(self, star_luminosity, distance_au, albedo, optical_depth):
        """
        Calculates Surface Temperature (Ts) using the Radiative Transfer equation.
        T_s^4 = [S(1 - alpha) / 4*sigma] * (1 + tau)
        """
        # Stellar Flux (S) = Luminosity / (4 * PI * distance^2)
        distance_meters = distance_au * self.AU
        flux = star_luminosity / (4 * np.pi * (distance_meters**2))
        
        # Basic Blackbody Temperature
        t_base_fourth = (flux * (1 - albedo)) / (4 * self.STEFAN_BOLTZMANN)
        
        # Add Greenhouse Effect (optical_depth represents CO2/H2O concentration)
        t_surface_fourth = t_base_fourth * (1 + optical_depth)
        
        t_surface = t_surface_fourth**0.25
        return t_surface

    def evaluate_habitability(self, temp, is_protected):
        """
        Final scoring based on the 'Goldilocks Zone' (273K to 373K for liquid water).
        """
        score = 0
        
        # 1. Temperature Check (Liquid Water)
        if 273 <= temp <= 373:
            score += 60  # Primary condition met
        elif 250 <= temp <= 400:
            score += 30  # Marginally habitable (extreme ice/heat)
        else:
            score += 0   # Dead zone
            
        # 2. Radiation Protection Check
        if is_protected:
            score += 40  # Atmosphere is safe
        else:
            score += 10  # Atmosphere is being stripped, low chance of life
            
        return score

# --- Quick Test Block ---
if __name__ == "__main__":
    calc = HabitabilityCalculator()
    
    # Simulate an Earth-like planet
    temp = calc.calculate_surface_temp(3.828e26, 1.0, 0.3, 0.1)
    mag, protected = calc.calculate_magnetosphere(7.29e-5, 3.48e6, 13000)
    score = calc.evaluate_habitability(temp, protected)
    
    print(f"Test Planet Results:")
    print(f"Surface Temp: {temp:.2f} K")
    print(f"Magnetic Protection: {protected}")
    print(f"Habitability Score: {score}/100")