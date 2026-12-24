"""Fig. 8: numerical isothermal speed against the analytic approximation."""
from isothermal_contours import draw

if __name__ == "__main__":
    draw("isothermal_num_ana_comparison.pdf", comparison=True)
