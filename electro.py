# Electromagnetics scattering lab

# This script sets up the parameters for an electromagnetics simulation.
# The goal of the simulation is to solve the scattering and propagation
# of an electromagnetic wave through a polymer layer on a substrate with given properties.
# The parameters of the wave and the media are defined below.

# Written by: Max Engels, 5553725
# Date: 2024-06-10
# Course: Electromagnetics (EE4C05)

import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c, mu_0, epsilon_0

# Constants
# Birthdate: 25-12-2003
D1 = 2
D2 = 5
M1 = 1
M2 = 2
Y1 = 2
Y2 = 0
Y3 = 0
Y4 = 3
freq = (M2+1) * (D2+1) * 1e9  # Frequency in Hz
mode = 'TE'  # Mode of propagation
epsi_1 = 1 * epsilon_0  # Permittivity polymer layer
mu_1 = (1+D2+M2) * mu_0 # Permeability polymer layer
epsi_2 = ((Y3+Y4)/4 + 1) * epsilon_0 # Permittivity substrate
mu_2 = 1 * mu_0 # Permeability substrate
h = (M2+1) * 1e-2 # Layer thickness in m



# Print all constants
print(f"Frequency: {freq/1e9} GHz")
print(f"Permittivity layer: {epsi_1/epsilon_0} * epsilon_0")
print(f"Permeability layer: {mu_1/mu_0} * mu_0")
print(f"Permittivity substrate: {epsi_2/epsilon_0} * epsilon_0")
print(f"Permeability substrate: {mu_2/mu_0} * mu_0")
print(f"Layer thickness: {h*1e2} cm")

# Derive analytic equations for the reflection and transmission coefficients
# in matrix form.
def calculate_admittance(epsi_1, mu_1, epsi_2, mu_2, h, freq, theta_inc):
    
    # Calculate wave numbers
    k0 = 2 * np.pi * freq / c
    k1 = k0 * np.sqrt(epsi_1 * mu_1 / (epsilon_0 * mu_0))
    k2 = k0 * np.sqrt(epsi_2 * mu_2 / (epsilon_0 * mu_0))    
    kx = k0 * np.sin(theta_inc)
    
    #calculate the z component of the wave vector in each medium
    kz0 = k0 * np.cos(theta_inc)
    kz1 = np.sqrt(k1**2 - kx**2)
    kz2 = np.sqrt(k2**2 - kx**2)
    
    # Calculate phase thickness of the layer
    delta_1 = kz1 * h
    delta_2 = kz2 * h
    
    # calculate the admittance in each medium
    Y0 = kz0 / mu_0 
    Y1 = kz1 / mu_1
    Y2 = kz2 / mu_2 
    
    return Y0, Y1, Y2, delta_1, delta_2


def reflection_transmission_matrix_TE(Y0, Y1, Y2, delta_1, delta_2):
    # Set up the reflection and transmission matrix
    ref_tr_mat = np.array([[-1, 1, 1, 0],
                           [Y0, Y1, -Y1, 0],
                           [0, np.exp(-1j * delta_1), np.exp(1j * delta_1), -1*np.exp(-1j * delta_2)],
                           [0, Y1 * np.exp(-1j * delta_1), -Y1 * np.exp(1j * delta_1), -Y2 * np.exp(-1j * delta_2)]])

    b = np.array([[1], [Y0], [0], [0]])
    
    x = np.linalg.inv(ref_tr_mat) @ b
    return x

# Example usage
theta_inc = np.pi/3  # Normal incidence
Y0,Y1,Y2,delta_1, delta_2 = calculate_admittance(epsi_1, mu_1, epsi_2, mu_2, h, freq, theta_inc)
res = reflection_transmission_matrix_TE(Y0, Y1, Y2, delta_1, delta_2)

# Plot the results for different angles of incidence
angles = np.linspace(0, np.pi/2, 100)
reflections = []
A = []
B = []
transmissions = []

ref_mag = []
A_mag = []
B_mag = []
trans_mag = []

ref_sqr = []
trans_sqr = []

Y0_list = []
Y1_list = []
Y2_list = []

for angle in angles:
    Y0,Y1,Y2,delta_1,delta_2 = calculate_admittance(epsi_1, mu_1, epsi_2, mu_2, h, freq, angle)
    res = reflection_transmission_matrix_TE(Y0, Y1, Y2, delta_1, delta_2)
    reflections.append(res[0,0])
    A.append(res[1,0])
    B.append(res[2,0])
    transmissions.append(res[3,0])
    
    Y0_list.append(Y0)
    Y1_list.append(Y1)
    Y2_list.append(Y2)
    
    ref_mag.append(np.abs(res[0,0]))
    ref_sqr.append(np.abs(res[0,0])**2)
    A_mag.append(np.abs(res[1,0]))
    B_mag.append(np.abs(res[2,0]))
    trans_mag.append(np.abs(res[3,0]))
    trans_sqr.append(np.abs(res[3,0])**2)

plt.figure()
plt.plot(angles * 180 / np.pi, ref_mag, label='Reflection Coefficient |R|')
plt.plot(angles * 180 / np.pi, trans_mag, label='Transmission Coefficient |t|')
plt.xlabel('Angle of Incidence (degrees)')
plt.ylabel('Coefficient')
plt.title('Reflection and Transmission Coefficients vs Angle of Incidence')
plt.legend()
plt.grid()
plt.savefig('reflection_transmission_vs_angle.png')

# Show conservation of energy through transmission and reflection coefficients

T_trans = (np.array(Y2_list)/np.array(Y0_list)) * trans_sqr
plt.figure()
plt.plot(angles * 180 / np.pi, np.array(T_trans) + np.array(ref_sqr), label='|R|^2 + |T|^2')
plt.plot(angles * 180 / np.pi, ref_sqr, label='|R|^2')
plt.plot(angles * 180 / np.pi, T_trans, label='|T|^2')

# Add coloured vertical bars that add up to 1
for i in range(len(angles)-1):
    plt.fill_between([angles[i] * 180 / np.pi, angles[i+1] * 180 / np.pi], 0, ref_sqr[i], color='orange', alpha=0.3)
    plt.fill_between([angles[i] * 180 / np.pi, angles[i+1] * 180 / np.pi], ref_sqr[i], ref_sqr[i] + T_trans[i], color='green', alpha=0.3)

plt.xlabel('Angle of Incidence (degrees)')
plt.ylabel('Sum of Coefficients')
plt.title('Conservation of Energy Check')
plt.legend()
plt.grid()
plt.savefig('reflection_transmission_power.png')

#inverse problem: fitting eps1, mu1 from two |Γ| at two angles


# inverse solver (two |Γ| at two angles) 
def fit_eps_mu_from_two_angles_TE(
    epsi_2, mu_2, f,
    theta_a, R_a, theta_b, R_b,
    mu_bounds=(1.0*mu_0, 10.0*mu_0),
    h_bounds=(1e-2, 10e-2),
    grid_N=(121, 121)  # (eps_N, mu_N)
):
    # Unpack bounds and grid sizes
    h_min, h_max = h_bounds
    mu_min,  mu_max  = mu_bounds
    h_N, mu_N      = grid_N

    # full 2D search (eps1, mu1)
    h_grid = np.linspace(h_min, h_max, h_N)
    mu_grid  = np.linspace(mu_min,  mu_max,  mu_N)

    err = np.zeros(grid_N)
    i = -1
    for h in h_grid:
        i += 1
        j = -1
        for mu1 in mu_grid:
            j += 1
            Y_a = calculate_admittance(epsilon_0, mu1, epsi_2, mu_2, h, freq, theta_a)
            G_a = reflection_transmission_matrix_TE(Y_a[0], Y_a[1], Y_a[2], Y_a[3], Y_a[4])[0,0]
            Y_b = calculate_admittance(epsilon_0, mu1, epsi_2, mu_2, h, freq, theta_b)
            G_b = reflection_transmission_matrix_TE(Y_b[0], Y_b[1], Y_b[2], Y_b[3], Y_b[4])[0,0]
            err[i,j] = ((np.abs(G_a) - R_a)**2 + (np.abs(G_b) - R_b)**2)

    return err

ref_1 = calculate_admittance(epsi_1, mu_1, epsi_2, mu_2, h, freq, np.deg2rad(15))
ref_2 = calculate_admittance(epsi_1, mu_1, epsi_2, mu_2, h, freq, np.deg2rad(30))
res_1 = reflection_transmission_matrix_TE(ref_1[0], ref_1[1], ref_1[2], ref_1[3], ref_1[4])
res_2 = reflection_transmission_matrix_TE(ref_2[0], ref_2[1], ref_2[2], ref_2[3], ref_2[4])
R_a = np.abs(res_1[0,0])
R_b = np.abs(res_2[0,0])

err = fit_eps_mu_from_two_angles_TE(
    epsi_2, mu_2, freq,
    np.deg2rad(15), R_a, np.deg2rad(30), R_b,
    h_bounds=(1e-2, 10e-2),
    mu_bounds=(1.0*mu_0, 10.0*mu_0),
    grid_N=(800, 800)
)
# Take minimum error and corresponding eps1, mu1
min_err = min(err[i][j] for i in range(len(err)) for j in range(len(err[0])))
min_index = np.argmin(err)
h_N, mu_N = 800, 800
h_grid = np.linspace(1.0e-2, 10.0e-2, h_N)
mu_grid  = np.linspace(1.0*mu_0, 10.0*mu_0, mu_N)
#print(mu_grid/mu_0)
#print(h_grid)
h_best = h_grid[min_index // mu_N]
mu1_best  = mu_grid[min_index % mu_N]

# Print results
print(f"True values:    h = {h:.2f}, mu1 = {mu_1/mu_0:.2f} * mu_0")
print(f"Fitted values:  h = {h_best:.2f}, mu1 = {mu1_best/mu_0:.2f} * mu_0")
print(f"Minimum error: {min_err:.6e}")

# Plot error landscape
err = np.array(err).reshape((800, 800))
plt.figure()
plt.imshow(err, extent=(0.0, 0.1, 1.0, 10.0), origin='lower', aspect='auto')
# make the color map logarithmic
plt.colorbar(label='Error', spacing='proportional')
plt.scatter((h), (mu_1/mu_0), color='red', label='True Value')
plt.scatter((h_best), (mu1_best/mu_0), color='blue', label='Fitted Value')
plt.xlabel('Layer Thickness (m)')
plt.ylabel('Relative Permeability (μ1/μ0)')
plt.title('Parameter Sweep for Inverse Problem (800x800 grid)')
plt.legend()
plt.savefig('parameter_sweep_inverse_problem_800.png')
