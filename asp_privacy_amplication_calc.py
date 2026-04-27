import numpy as np
import sympy as sp
import math
from scipy.optimize import fsolve, least_squares
from sympy.solvers import solve
from sympy import Symbol
from decimal import Decimal
import matplotlib.pyplot as plt


def fun(x, p):
    # p = 3.477622500401386
    # x = 0.098
    # print(-1 / (2 * x + 1) - p * np.log(p) - p * np.log(1 - 2 * x * p) - p)
    return -1 / (2 * x + 1) - p * np.log(p) - p * np.log(1 - 2 * x * p) - p

def f_derivative_ideal(x, k):
    b = x[0]
    # k = x[1]
    denominator = (2 * b * k + 1)
    denominator_squared = denominator ** 2
    denominator_cubed = denominator ** 3

    G_part = (
        ((k - 1) ** 2 * b ** 2 + 2 * (k - 1) * b + 1) / (2 * denominator_squared) * np.log(((k - 1) * b + 1) / denominator)
        - ((k - 1) ** 2 * b ** 2 + 2 * (k - 1) * b) / (4 * denominator_squared)
        - (1 / (2 * denominator_squared)) * np.log(1 / denominator)
        + (1 / (4 * denominator_squared))
    )
    term1 = (4 * k / (k - 1)) * G_part

    s_prime = ((k - 1) * (2 * k - 1) * b + k) / denominator_squared
    s = ((k - 1) * b + 1) / denominator
    G_prime_part = (
        s_prime * s * np.log(s)
        + (2 * k / denominator_cubed) * np.log(denominator)
        - (k / denominator_cubed)
    )
    term2 = (2 * denominator) / (k - 1) * G_prime_part

    numerator_u = -(k - 1) * b ** 2 + (2 * k - 2) * b + 1
    u = numerator_u / denominator
    g_prime = -2 * (k - 1) * b + (2 * k - 2)
    h_prime = 2 * k
    u_prime_numerator = g_prime * denominator - numerator_u * h_prime
    u_prime = u_prime_numerator / denominator_squared
    term3 = u_prime * (np.log(u) + 1)

    p = k / denominator
    term4 = 2 * p * np.log(p)

    p_prime = -2 * k ** 2 / denominator_squared
    term5 = 2 * b * p_prime * (np.log(p) + 1)

    q_prime = -2 * k / denominator_squared
    q = 1 / denominator
    term6 = q_prime * (np.log(q) + 1)

    return term1 + term2 + term3 + term4 + term5 + term6





def f_and_derivative(x, k):
    """
    Compute f(b) and its derivative f'(b) for given b and constant k.

    Parameters:
    - b: float or numpy array
    - k: float (constant)

    Returns:
    - f_prime_val: value of f'(b)
    """
    b = x[0]
    D = 2 * b * k + 1
    p = k / D
    q = 1 / D

    p_prime = -2 * k ** 2 / D ** 2
    q_prime = -2 * k / D ** 2

    # Intermediate terms
    k_minus_1 = k - 1

    C1 = q * (b + 0.5 * k_minus_1 * b ** 2)
    L1 = q * (1 + 0.5 * k_minus_1 * b)
    A = 1 - q * (k_minus_1 * b ** 2 + 2 * b)

    # Avoid log of zero or negative by adding a small epsilon
    eps = 1e-15
    log_L1 = np.log(L1 + eps)
    log_A = np.log(A + eps)
    log_p = np.log(p + eps)
    log_q = np.log(q + eps)

    # Derivatives of intermediate terms
    C1_prime = q_prime * (b + 0.5 * k_minus_1 * b ** 2) + q * (1 + k_minus_1 * b)
    L1_prime = q_prime * (1 + 0.5 * k_minus_1 * b) + q * 0.5 * k_minus_1
    A_prime = - (q_prime * (k_minus_1 * b ** 2 + 2 * b) + q * (2 * k_minus_1 * b + 2))

    # Compute f'(b)
    term1_prime = 2 * (C1_prime * log_L1 + C1 * L1_prime / L1)
    term2_prime = A_prime * (log_A + 1)
    term3_prime = 2 * (p * log_p + b * p_prime * (log_p + 1))
    term4_prime = q_prime * (log_q + 1)

    f_prime_val = term1_prime + term2_prime + term3_prime + term4_prime

    return f_prime_val





def derivative_f(x, k):
    b = x[0]
    denom = 2 * b * k + 1
    denom_sq = denom ** 2

    p = k / denom
    q = 1 / denom
    dp = -2 * k**2 / denom_sq
    dq = -2 * k / denom_sq

    A = q * b + 0.5 * (p - q) * b**2
    B = q + 0.5 * (p - q) * b
    C = 1 - (p - q) * b**2 - 2 * q * b

    dA = dq * b + q + 0.5 * (dp - dq) * b**2 + (p - q) * b
    dB = dq + 0.5 * (dp - dq) * b + 0.5 * (p - q)
    dC = - (dp - dq) * b**2 - 2 * (p - q) * b - 2 * dq * b - 2 * q

    epsilon = 1e-15
    B_safe = max(B, epsilon)
    C_safe = max(C, epsilon)
    p_safe = max(p, epsilon)
    q_safe = max(q, epsilon)

    term1 = -2 * (dA * math.log(B_safe) + A * dB / B_safe)
    term2 = - dC * (math.log(C_safe) + 1)
    term3 = 2 * (p_safe * math.log(p_safe) + b * dp * math.log(p_safe) + b * dp)
    term4 = dq * (math.log(q_safe) + 1)

    return term1 + term2 + term3 + term4






def df_db(x, k):
    b = x[0]
    Db = 2 * b * k + 1  # denominator term

    # p and q
    p = k / Db
    q = 1 / Db

    # derivatives of p and q
    dp_db = -2 * k**2 / (Db**2)
    dq_db = -2 * k / (Db**2)
    d_p_minus_q_db = dp_db - dq_db  # derivative of (p - q)

    # A, B, C, D terms
    A = q * b + 0.5 * (p - q) * b**2
    B = q + 0.5 * (p - q) * b - 1
    C = 1 - (p - q) * b**2 - 2 * q * b
    D_term = - (p - q) * b**2 - 2 * q * b

    # derivatives of A, B, C, D
    dA_db = q + b * dq_db + b * (p - q) + 0.5 * b**2 * d_p_minus_q_db
    dB_db = dq_db + 0.5 * (b * d_p_minus_q_db + (p - q))
    dC_db = -2 * b * (p - q) - b**2 * d_p_minus_q_db - 2 * q - 2 * b * dq_db
    dD_db = dC_db  # same as dC_db

    # derivative of f(b)
    dfdb = -2 * (dA_db * B + A * dB_db) - (dC_db * D_term + C * dD_db)

    return dfdb

def fano_df_db(x, k):
    b = x[0]
    return 4 * b ** 2 * (2 * k ** 2 * np.log(k)) + (2 * b * k + 1) ** 2 * (2 * k / (4 * b ** 2 * k + 2 * b) - 2 * np.log(2 * b * k + 1))


def calc_amplified_eps(eps, n, delta):
    # eps0 = 5
    # delta = 1e-6
    # n = 100000
    # k = 8   # fake user number, total number is k + 1

    b_sw_k_solution_candidate = []
    C = 1 - 1/np.exp(2)
    # solution_list = np.linspace(1.1, 150, 10000)  # k domain
    solution_list = np.linspace(0.001, 1, 10000)  # 1/k domain####1e-32###0.001
    # solution_list = np.linspace(0.0001, 0.5, 10000) # b domain
    # solution_list = solution_list / 10
    amplified_eps = 0
    derivative_value = 10
    for i in range(len(solution_list)):

        # b = Symbol('b', real = True, positive = True)
        # # q = 1 - 2*b_sw*p
        #
        # k = solution_list[i]
        # Db = 2 * b * k + 1  # denominator term
        #
        # # p and q
        # p = k / Db
        # q = 1 / Db
        #
        # # derivatives of p and q
        # dp_db = -2 * k ** 2 / (Db ** 2)
        # dq_db = -2 * k / (Db ** 2)
        # d_p_minus_q_db = dp_db - dq_db  # derivative of (p - q)
        #
        # # A, B, C, D terms
        # A = q * b + 0.5 * (p - q) * b ** 2
        # B = q + 0.5 * (p - q) * b - 1
        # C = 1 - (p - q) * b ** 2 - 2 * q * b
        # D_term = - (p - q) * b ** 2 - 2 * q * b
        #
        # # derivatives of A, B, C, D
        # dA_db = q + b * dq_db + b * (p - q) + 0.5 * b ** 2 * d_p_minus_q_db
        # dB_db = dq_db + 0.5 * (b * d_p_minus_q_db + (p - q))
        # dC_db = -2 * b * (p - q) - b ** 2 * d_p_minus_q_db - 2 * q - 2 * b * dq_db
        # dD_db = dC_db  # same as dC_db
        #
        # # derivative of f(b)
        # dfdb = -2 * (dA_db * B + A * dB_db) - (dC_db * D_term + C * dD_db)
        # b_sw = solve(dfdb, b)[0]
        # # print(b_sw)
        # b_sw = float(b_sw)
        # -----------------------------------------------------------------------------------------------

        # k = solution_list[i]
        # b = Symbol('b', real=True, positive=True)
        # # equation = 4 * b**2 * (2 * k**2 * sp.log(k)) + (2 * b * k + 1)**2 * (2*k / (4*b**2*k + 2*b) - 2 * sp.log(2*b*k + 1))
        # log_term = 2*b*k + 1
        # aappro_log_term = 3*(log_term - 1) * (log_term + 1) / (log_term**2 + 4 * log_term + 1)
        # equation = 4 * b ** 2 * (2 * k ** 2 * sp.log(k)) + (2 * b * k + 1) ** 2 * (2 * k / (4 * b ** 2 * k + 2 * b) - 2 * aappro_log_term)
        # b_sw_list = solve(equation, b)
        # b_sw_list.sort()
        # b_sw = b_sw_list[0]
        # b_sw = float(b_sw)
        # print(b_sw)
        # -----------------------------------------------------------------------------------------------

        # k = solution_list[i]
        # result = least_squares(fano_df_db, [0.0001], bounds=([0.001, 0.4]), args=([k]))
        # b_sw = result["x"][0]
        # print(b_sw)
        # -----------------------------------------------------------------------------------------------


        # k = solution_list[i]
        # b_sw = ((k * np.log(k)) - k + 1) / (2 * k * (k - 1 - np.log(k)))
        # p = k / (2 * b_sw * k + 1)
        # q = 1 / (2 * b_sw * k + 1)

        k = 1/solution_list[i]
        # k = 1.9
        # b_sw = fsolve(f_derivative, np.array([0.001]), args=(k))[0]
        result = least_squares(derivative_f, [0.005], bounds=([0.001, 0.4]), args=([k]))
        b_sw = result["x"][0]
        # k = result["x"][1]
        # print("b_sw", b_sw)
        #-----------------------------------------------------------------------------------------------
        p = k / (2 * b_sw * k + 1)
        q = 1 / (2 * b_sw * k + 1)

        # print("b_sw", b_sw)
        # print("k", k)
        # print(derivative_f([b_sw], k))

        # eps0 = solution_list[i]
        # ee = np.exp(eps0)
        # b_sw = ((eps0 * ee) - ee + 1) / (2 * ee * (ee - 1 - eps0))
        # p = ee / (2 * b_sw * ee + 1)
        # q = 1 / (2 * b_sw * ee + 1)

        gamma = (1 + 2 * b_sw) * q

        upper_bound_blanket = p * (1 + 2 * b_sw) - np.exp(eps) * q * (1 + 2 * b_sw)
        lower_bound_blanket = q * (1 + 2 * b_sw) - np.exp(eps) * p * (1 + 2 * b_sw)

        a = np.exp(eps) - 1
        b = upper_bound_blanket - lower_bound_blanket

        # print("calc delta", b ** 2 / (4 * gamma * n * a) * np.exp(-C * gamma * n * np.min([1, a**2 / b**2])))

        # power_order = (np.exp(eps) - 1) ** 2 / (gamma * (np.exp(eps) + 1)**2 * (np.exp(eps0) - np.exp(-eps0))**2)


        # calc_delta = 1 / (gamma * n) * b**2 / (4 * a) * np.exp(-C * gamma * n * np.min([1, a**2 / b**2]))
        calc_delta = 1 / (gamma * n) * b ** 2 / (4 * a) * np.exp(-gamma * n * (1 - np.exp(-2 * a ** 2 / b ** 2)))

        # calc_delta = gamma * (np.exp(eps) + 1)**2 * (np.exp(eps0) - np.exp(-eps0))**2 / (4 * n * (np.exp(eps) - 1)) * np.exp(-C * n * np.min([gamma, power_order]))

        # print("p * b", p * b_sw)
        # print("p: {}, b: {}, delta: {}".format(p, b_sw, calc_delta))
        # print("calc delta", calc_delta)

        # if k == 0:
        #     power_order = np.min([1/eps0, (np.exp(eps) - 1)**2 / (np.exp(eps) + 1)**2 / (np.exp(eps0) - np.exp(-eps0))**2])
        #     calc_delta = (np.exp(eps) + 1)**2 * (np.exp(eps0) - np.exp(-eps0))**2 / (4 * n * (np.exp(eps) - 1)) * np.exp(-C * n * power_order)


        if calc_delta < delta:
            # k = solution_list[i]
            # print([b_sw, k])
            b_sw_k_solution_candidate.append([b_sw, k])
            # print(b_sw_k_solution_candidate)
            # print("amplified epsilon:", solution_list[i])
            # return solution_list[i]
        # else:
            # return amplified_eps, b_sw
            # return k, b_sw


        # if calc_delta < delta:
        #     if np.fabs(f_and_derivative([b_sw], k)) < derivative_value:
        #         final_k = k
        #         final_b = b_sw
        #         derivative_value = np.fabs(f_and_derivative([b_sw], k))
        #         print("derivative_value", derivative_value)

    if (np.array(b_sw_k_solution_candidate)[:, 1] > 5).any():
        b_sw_k_solution_candidate.sort(key=lambda item: item[1])
    else:
        b_sw_k_solution_candidate.sort(key=lambda item: item[1])

    # b_sw_k_solution_candidate.sort(key=lambda item: item[1])
    #print(b_sw_k_solution_candidate)
    # b_sw = b_sw_k_solution_candidate[-1][0]
    # k = b_sw_k_solution_candidate[-1][-1]
    return b_sw_k_solution_candidate[-1][0], b_sw_k_solution_candidate[-1][-1]
    # return final_b, final_k

# eps = 1
# delta = 1e-5
# n = 100000
# b, k = calc_amplified_eps(eps, n, delta)
# print(b, k)
# print(f_and_derivative([b], k))
