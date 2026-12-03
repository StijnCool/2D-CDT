import matplotlib.pyplot as plt
from cdt import Triangulation
from cdt.visualize import plot_triangulation

T = 20
N = T**2

triangulation = Triangulation(N, T)
triangulation.check_consistency()

plot_triangulation(triangulation, filename='flat_torus_initial.png', do_relaxation=False)
plot_triangulation(triangulation, filename='flat_torus_relaxed.png', do_relaxation=True)
plt.show()

# run with python -m tests.plot_flat_torus