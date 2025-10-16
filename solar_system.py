# -*- coding: utf-8 -*-
"""
Created on Wed Mar 19 15:56:42 2025

@author: zzk
"""
# Do not go gentle into that good night
# I type this phrase every time I program, from my favourite movie: Interstellar.
"""
This Python programme simulates the orbital motion of planets around the Sun, 
including a satellite flyby of Mars 
It uses numerical integration methods (Beeman, Euler-Cromer, Direct Euler) to solve the Newtonian equations of motion for multi-body gravitational systems. 
The equations of motion for multi-body gravitational systems.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# If you can't run the animation in spyder, type %matplotlib qt  in the control box.


REAL_ORBITAL_PERIODS = {
    "mercury": 0.241,
    "venus": 0.615,
    "earth": 1.00,
    "mars": 1.88,
    "jupiter": 11.9
}

class Body:
    def __init__(self, name, mass, position, velocity, color):
        self.name = name
        self.mass = mass
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        self.acceleration = np.zeros(3)
        self.prev_acceleration = np.zeros(3)
        self.prev_prev_acceleration = np.zeros(3)
        self.color = color
        self.last_cross_time = None
        self.orbital_period = None
        self.has_printed_orbital_period = False

def read_config(file_path):
    # Putting parameters into json works really well, no code changes required. Just modify the json config file to get a different output, great!
    with open(file_path, 'r') as f:
        data = json.load(f)

    dt = 0.005 # I tried many values of dt, but ended up choosing 0.005 in order to make the simulation more accurate
    G = data["grav_const"]
    num_iterations = 6000 # I started out setting 100000 in the example file and waited a really long time to get the final output.
    bodies = []

    for body_data in data["bodies"]:
        name = body_data["name"]
        mass = body_data["mass"]
        r = body_data["orbital_radius"]
        color = body_data["colour"]

        position = np.array([r, 0.0, 0.0])

        if name.lower() == "sun":
           velocity = np.array([0.0, 0.0, 0.0])

        elif name.lower() == "satellite":
           earth = next(b for b in bodies if b.name.lower() == "earth")
           satellite_velocity_relative = np.array([0.0, 0.65, 0.0])  # 42 is a cosmic truth, but .65 is more appropriate here :)
           velocity = earth.velocity + satellite_velocity_relative

        else:
            sun_mass = next(b["mass"] for b in data["bodies"] if b["name"].lower() == "sun")
            v_mag = np.sqrt(G * sun_mass / r)
            velocity = np.array([0.0, v_mag, 0.0])



        bodies.append(Body(name, mass, position, velocity, color))

    return bodies, dt, G, num_iterations

def compute_accelerations(bodies, G):
    # Debug : once forgetting to zero acceleration caused the Earth to fly out of the galaxy
    for body in bodies:
        body.acceleration = np.zeros(3)

    n = len(bodies)
    for i in range(n):
        for j in range(i+1, n):
            rij = bodies[j].position - bodies[i].position
            r_mag = np.linalg.norm(rij) + 1e-10

            if r_mag > 1e-10:
                acceleration = G * bodies[j].mass * (rij / (r_mag**3))
                bodies[i].acceleration += acceleration
                bodies[j].acceleration -= acceleration * (bodies[i].mass / bodies[j].mass)

def compute_total_energy(bodies, G):
    kinetic_energy = sum(0.5 * body.mass * np.linalg.norm(body.velocity) ** 2 for body in bodies)

    potential_energy = 0
    for i in range(len(bodies)):
        for j in range(i+1, len(bodies)):
            r_ij = np.linalg.norm(bodies[j].position - bodies[i].position) + 1e-10
            potential_energy -= G * bodies[i].mass * bodies[j].mass / r_ij

    total_energy = kinetic_energy + potential_energy
    return kinetic_energy, potential_energy, total_energy

def beeman_step(bodies, dt, G):
    for body in bodies:
        body.position += (
            body.velocity * dt
            + (4 * body.prev_acceleration - body.prev_prev_acceleration) * (dt**2) / 6
        )

    compute_accelerations(bodies, G)

    for body in bodies:
        a_new = body.acceleration.copy()
        a_current = body.prev_acceleration
        a_prev = body.prev_prev_acceleration
        body.velocity += (2 * a_new + 5 * a_current - a_prev) * dt / 6

        body.prev_prev_acceleration = body.prev_acceleration.copy()
        body.prev_acceleration = a_new.copy()
        
def euler_cromer_step(bodies, dt, G):
    compute_accelerations(bodies, G)
    for body in bodies:
        body.velocity += body.acceleration * dt
        body.position += body.velocity * dt

def direct_euler_step(bodies, dt, G):
    compute_accelerations(bodies, G)
    for body in bodies:
        body.position += body.velocity * dt
        body.velocity += body.acceleration * dt


def compute_orbital_error(name, simulated_period):
    if name.lower() in REAL_ORBITAL_PERIODS:
        real_period = REAL_ORBITAL_PERIODS[name.lower()]
        error = abs(simulated_period - real_period) / real_period * 100
        print(f"{name} Inaccuracy: {error:.2f}% (Simulate: {simulated_period:.2f} years, Real: {real_period} years)")

def plot_energy(energy_log):
    if len(energy_log) == 0:
        print("Warning: No energy data recorded.")
        return

    times, energies = zip(*energy_log)
    plt.figure(figsize=(8, 5))
    plt.plot(times, energies, label="Total Energy")
    plt.xlabel("Time (years)")
    plt.ylabel("Energy")
    plt.title("Total Energy vs Time")
    plt.legend()
    plt.show()

def save_energy_to_txt(energy_log, filename="energy_log.txt"):
    with open(filename, 'w') as file:
        file.write("Time (years)\tTotal Energy\n")
        for time, energy in energy_log:
            file.write(f"{time:.4f}\t{energy:.8f}\n")

def simulate(method="beeman"):  
    # Changing num_iterations to a smaller size can be a quick test, but orbital period detection will be inaccurate
    global ani
    bodies, dt, G, num_iterations = read_config("solar.json")
    
    # Acceleration initialisation (important! Otherwise the first two steps of historical data will be wrong)
    
    compute_accelerations(bodies, G)
    for body in bodies:
        body.prev_prev_acceleration = body.acceleration.copy()
        body.prev_acceleration = body.acceleration.copy()

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim(-5.5, 5.5) # Slightly flared by Jupiter's orbit
    ax.set_ylim(-5.5, 5.5)
    ax.set_xlabel("X Position (AU)")
    ax.set_ylabel("Y Position (AU)")
    ax.set_title(f"Solar System Simulation ({method.capitalize()} Method)")

    trajectory_lines = {body.name: ax.plot([], [], color=body.color, linewidth=0.5)[0] for body in bodies}
    scatters = ax.scatter(
        [body.position[0] for body in bodies],
        [body.position[1] for body in bodies],
        c=[body.color for body in bodies], s=40
    )

    history_x = {body.name: [] for body in bodies}
    history_y = {body.name: [] for body in bodies}
    closest_distance_to_mars = np.inf
    closest_time_to_mars = 0
    energy_log = []
    completed_orbits = []
    energy_plot_generated = [False]

    def update(frame):
        nonlocal closest_distance_to_mars, closest_time_to_mars

        satellite = next(b for b in bodies if b.name.lower() == "satellite")
        mars = next(b for b in bodies if b.name.lower() == "mars")
        earth = next(b for b in bodies if b.name.lower() == "earth")

        distance_satellite_mars = np.linalg.norm(satellite.position - mars.position)
        if distance_satellite_mars < closest_distance_to_mars:
            closest_distance_to_mars = distance_satellite_mars
            closest_time_to_mars = frame * dt

        distance_satellite_earth = np.linalg.norm(satellite.position - earth.position)
        if distance_satellite_earth < 0.01:
            print(f"Satellite returned to Earth after {frame * dt:.2f} years ！")
            
        # Choice of integration methods (if-else is simple but efficient and conforms to the KISS principle)
        if method == "beeman":
            beeman_step(bodies, dt, G)
        elif method == "euler-cromer":
            euler_cromer_step(bodies, dt, G)
        elif method == "direct-euler":
            direct_euler_step(bodies, dt, G)
        else:
            raise ValueError("Unsupported integration method!")

        if frame % 50 == 0:
            # After experimentation, recording every 50 steps was eventually chosen as a reasonable compromise.
            _, _, total_energy = compute_total_energy(bodies, G)
            energy_log.append((frame * dt, total_energy))

        x_coords = [body.position[0] for body in bodies]
        y_coords = [body.position[1] for body in bodies]
        scatters.set_offsets(np.column_stack((x_coords, y_coords)))

        for body in bodies:
            history_x[body.name].append(body.position[0])
            history_y[body.name].append(body.position[1])
            trajectory_lines[body.name].set_data(history_x[body.name], history_y[body.name])

            if len(history_x[body.name]) > 2 and history_x[body.name][-2] < 0 <= history_x[body.name][-1]:
                if body.last_cross_time is None:
                    body.last_cross_time = frame * dt
                elif not body.has_printed_orbital_period:
                    body.orbital_period = (frame * dt) - body.last_cross_time
                    body.last_cross_time = frame * dt
                    body.has_printed_orbital_period = True
                    print(f" {body.name} orbital period: {body.orbital_period:.2f} years")
                    compute_orbital_error(body.name, body.orbital_period)
                    completed_orbits.append(body.name)

        if not energy_plot_generated[0] and len(completed_orbits) == len(bodies) - 1:
            energy_plot_generated[0] = True
            print("All planets complete a lap to generate the final energy curve")
            plot_energy(energy_log)

        if frame == num_iterations - 1:
            # Comparison with NASA data (dreaming of the day when it says ‘match successful’ here)
            print(f"Closest satellite flyby of Mars. {closest_distance_to_mars:.4f} AU")
            print(f"Satellite flyby time to Mars. {closest_time_to_mars:.2f} years")

            perseverance_travel_time = 0.57 # I hope to go to space with Nasa one day. xD
            travel_time_difference = abs(closest_time_to_mars - perseverance_travel_time)
            print(f"Time difference compared to NASA Perseverance: {travel_time_difference:.2f} years")

            satellite = next(b for b in bodies if b.name.lower() == "satellite")
            earth = next(b for b in bodies if b.name.lower() == "earth")
            final_distance_to_earth = np.linalg.norm(satellite.position - earth.position)
            
            # Here the satellite is checked to see if it's returned to the vicinity of the Earth.
            # In fact it was not realised at the beginning of the simulation that the satellite might not return.
            # The sensitivity of the initial velocity setting was not realised until the first run found that the satellite had missed the Earth.

            if final_distance_to_earth < 0.01:
                print("The satellite's coming home!")
            else:
                print("Satellites lost in deep space...")

            save_energy_to_txt(energy_log)
            print("The energy data has been saved to the energy_log.txt file.")

        return list(trajectory_lines.values()) + [scatters]

    ani = FuncAnimation(fig, update, frames=num_iterations, interval=10, blit=False) # I think 10 milliseconds to output a frame should be enough...
    plt.show()

if __name__ == "__main__":
     simulate(method="beeman")        # Beeman Method
    # simulate(method="euler-cromer") # Euler–Cromer Method
    # simulate(method="direct-euler") # Direct Euler Method
