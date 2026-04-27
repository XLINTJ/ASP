import numpy as np
from decimal import Decimal
import matplotlib.pyplot as plt


def calc_amplified_eps(eps, n, delta):
    # eps0 = 5
    # delta = 1e-6
    # n = 100000
    # k = 8   # fake user number, total number is k + 1

    # n = n
    C = 1 - 1/np.exp(2)
    solution_list = np.linspace(eps, 1000, 100000)
    # solution_list = solution_list / 10
    amplified_eps = 0
    for i in range(len(solution_list)):
        eps0 = solution_list[i]
        # eps0 = 8
        ee = np.exp(eps0)
        b_sw = ((eps0 * ee) - ee + 1) / (2 * ee * (ee - 1 - eps0))
        p = ee / (2 * b_sw * ee + 1)
        # print("p", p)
        q = 1 / (2 * b_sw * ee + 1)

        gamma = (1 + 2 * b_sw) * q

        upper_bound_blanket = p * (1 + 2 * b_sw) - np.exp(eps) * q * (1 + 2 * b_sw)
        lower_bound_blanket = q * (1 + 2 * b_sw) - np.exp(eps) * p * (1 + 2 * b_sw)

        a = np.exp(eps) - 1
        b = upper_bound_blanket - lower_bound_blanket

        # print("power", np.exp(-gamma * n * (1 - np.exp(-2*a**2 / b**2))))

        # print("calc delta", b ** 2 / (4 * gamma * n * a) * np.exp(-C * gamma * n * np.min([1, a**2 / b**2])))

        # power_order = (np.exp(eps) - 1) ** 2 / (gamma * (np.exp(eps) + 1)**2 * (np.exp(eps0) - np.exp(-eps0))**2)

        # calc_delta = 1 / (gamma * n) * b ** 2 / (4 * a) * np.exp(-gamma * n * (1 - np.exp(-2*a**2 / b**2)))
        calc_delta = 1 / (gamma * n) * b**2 / (4 * a) * np.exp(-C * gamma * n * np.min([1, a**2 / b**2]))

        # calc_delta = gamma * (np.exp(eps) + 1)**2 * (np.exp(eps0) - np.exp(-eps0))**2 / (4 * n * (np.exp(eps) - 1)) * np.exp(-C * n * np.min([gamma, power_order]))

        # print("p * b", p * b_sw)
        # print("p: {}, b: {}, delta: {}".format(p, b_sw, calc_delta))

        # if k == 0:
        #     power_order = np.min([1/eps0, (np.exp(eps) - 1)**2 / (np.exp(eps) + 1)**2 / (np.exp(eps0) - np.exp(-eps0))**2])
        #     calc_delta = (np.exp(eps) + 1)**2 * (np.exp(eps0) - np.exp(-eps0))**2 / (4 * n * (np.exp(eps) - 1)) * np.exp(-C * n * power_order)



        if calc_delta < delta:
            amplified_eps = solution_list[i]
            # print("amplified epsilon:", solution_list[i])
            # return solution_list[i]
        else:
            return amplified_eps

    return solution_list[-1]

# eps = 8
# delta = 1e-5
# n = 100000
# k = 0   # fake user number, total number is k + 1
# print(calc_amplified_eps(eps, n, delta))