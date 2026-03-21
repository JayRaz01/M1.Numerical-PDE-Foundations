"""
This is a simple implementation of the forward Euler method for solving the 2D heat equation.

Author: Jay Razdan
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def main():
    # Parameters
    L = 1.0
    W = 1.0 
    T = 5
    dx = 0.01
    dy = 0.01
    dt = 0.001
    alpha = 0.01
    rx = alpha * dt / dx**2
    ry = alpha * dt / dy**2

    # Discretization
    Nx = int(L/dx) + 1
    Nt = int(T/dt) + 1
    Ny = int(W/dy) + 1
    x = np.linspace(0, L, Nx)
    y = np.linspace(0, W, Ny)
    t = np.linspace(0, T, Nt)
    u = np.zeros((Nt, Nx, Ny))

    # Boundary conditions
    u[:,0,:] = 0
    u[:,-1,:] = 0
    u[:,:,0] = 0
    u[:,:,-1] = 0

    # Initial condition
    u[0,:,:] = np.sin(np.pi * x[:,np.newaxis]) * np.sin(np.pi * y[np.newaxis,:])

    # Time-stepping loop
    for n in range(Nt-1):
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                u[n+1,i,j] = (1-2*rx-2*ry)*u[n,i,j] + rx*(u[n,i-1,j] + u[n,i+1,j]) + ry*(u[n,i,j-1] + u[n,i,j+1])

    # Plotting
    fig, ax = plt.subplots(figsize=(8, 5))
    plt.subplots_adjust(bottom=0.25)

    im = ax.imshow(u[0,:,:], cmap='coolwarm', extent=[0, L, 0, W], origin='lower')
    plt.xlabel('Position X')
    plt.ylabel('Position Y')
    plt.title('2D Heat Equation Solution (Forward Euler) at T={:.2f}s'.format(T))
    plt.colorbar(label='Temperature')
    
    ax_time = plt.axes([0.25, 0.1, 0.65, 0.03])
    time_slider = Slider(ax_time, 'Time', 0, T, valinit=T, valstep=dt)
    def update(val):
        time_index = int(time_slider.val / dt)
        im.set_data(u[time_index,:,:])
        fig.canvas.draw_idle()

    time_slider.on_changed(update)
    plt.show()

if __name__ == "__main__":
    main()