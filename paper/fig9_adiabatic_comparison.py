"""Fig. 9: numerical adiabatic speed against the analytic approximation."""
from adiabatic_contours import draw

if __name__ == "__main__":
    draw("adiabatic_num_ana_comparison.pdf", comparison=True)
