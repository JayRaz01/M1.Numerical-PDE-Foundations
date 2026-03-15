"""
This is a simple implementation of the backward Euler method for solving the 1D heat equation.

Author: Jay Razdan
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.linalg as la

def main():
    # Parameters
    L = 1.0 
    T = 5
    dx = 0.01
    dt = 0.01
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

    # Coefficient matrix for the backward Euler method
    A = np.zeros((Nx-1, Nx-1))
    for i in range(Nx-1):
        A[i,i] = 1 + 2*r
        if i > 0:
            A[i,i-1] = -r
        if i < Nx-2:
            A[i,i+1] = -r
    
    # Time-stepping loop
    for n in range(Nt-1):
        b = u[n,:-1]
        u[n+1,:-1] = la.solve(A, b)

    # Plotting
    plt.figure(figsize=(8, 5))
    plt.imshow(u, extent=[0, L, 0, T], aspect='auto', cmap='coolwarm', origin='lower')
    plt.colorbar(label='Temperature')
    plt.xlabel('Position')
    plt.ylabel('Time')
    plt.title('1D Heat Equation Solution (Backward Euler)')
    plt.show()

if __name__ == "__main__":
    main()