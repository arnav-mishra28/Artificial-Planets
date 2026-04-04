import numpy as np

class StellarEvolution:
    def __init__(self, initial_mass):
        self.mass = initial_mass # In Solar Masses (M_sun)
        self.age = 0 # In millions of years
        self.stage = "Nebula"
        self.temperature = 10 # Kelvin
        self.luminosity = 0 # Watts
        self.is_dead = False

    def update_lifecycle(self, time_step_myr):
        self.age += time_step_myr
        
        # 1. Nebula -> Protostar -> Main Sequence
        if self.stage == "Nebula":
            self.temperature += 1e6 * time_step_myr
            if self.temperature >= 15e6: # Nuclear fusion threshold
                self.stage = "Main Sequence"
                self.luminosity = (self.mass**3.5) * 3.828e26 # Mass-Luminosity relation
        
        # 2. Main Sequence Life
        elif self.stage == "Main Sequence":
            # Lifespan T ~ 1/M^2.5
            lifespan = 10000 / (self.mass**2.5) 
            if self.age >= lifespan:
                self.trigger_death()

    def trigger_death(self):
        if self.mass < 8:
            self.stage = "White Dwarf"
            self.luminosity *= 0.01
        elif 8 <= self.mass < 20:
            self.stage = "Neutron Star"
            self.trigger_supernova()
        else:
            self.stage = "Black Hole"
            self.trigger_supernova()
        self.is_dead = True

    def trigger_supernova(self):
        print(f"💥 SUPERNOVA EVENT: Star of mass {self.mass}M_sun has collapsed!")
        # In a full simulation, this would send a shockwave to planets