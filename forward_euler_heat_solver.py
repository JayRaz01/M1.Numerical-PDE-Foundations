"""
This is a simple implementation of the forward Euler method for solving the 1D heat equation.

Author: Jay Razdan
"""

import numpy as np
import matplotlib.pyplot as plt

def main():
    # Parameters
    L = 1.0 
    T = 5
    dx = 0.01
    dt = 0.001
    alpha = 0.01
    r = alpha * dt / dx**2

    # Discretization
    Nx = int(L/dx) + 1
    Nt = int(T/dt) + 1
    x = np.linspace(0, L, Nx)
    t = np.linspace(0, T, Nt)
    u = np.zeros((Nt, Nx))

    # Boundary conditions
    u[:,0] = 0
    u[:,-1] = 0

    # Initial condition
    u[0,:] = np.sin(np.pi * x)

    # Time-stepping loop
    for n in range(Nt-1):
        for i in range(1, Nx-1):
            u[n+1,i] = (1-2*r)*u[n,i] + r*(u[n,i-1] + u[n,i+1])

    # Plotting
    plt.imshow(u, cmap='coolwarm', extent=[0, L, 0, T], aspect='auto', origin='lower')
    plt.colorbar(label='Temperature')
    plt.xlabel('Position')
    plt.ylabel('Time')
    plt.title('1D Heat Equation Solution (Forward Euler)')
    plt.show()

if __name__ == "__main__":
    main()