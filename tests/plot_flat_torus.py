import matplotlib.pyplot as plt
from cdt import Triangulation
from cdt.visualize import plot_triangulation


N = 720
T = 48

triangulation = Triangulation(N, T)
triangulation.check_consistency()

plot_triangulation(triangulation, filename='flat_torus_initial.png', do_relaxation=False)
plot_triangulation(triangulation, filename='flat_torus_relaxed.png', do_relaxation=True)
plt.show()