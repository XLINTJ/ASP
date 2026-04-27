import numpy as np
import random
from collections import Counter
#tdsc-PureDump



def A(Y_list, k):
    
    counter = Counter(Y_list)
    c = [0] * k
    for m in range(1, k + 1):
        c[m - 1] = counter[m]
    return c
def P(x, k, s):
    dummy_points = np.random.randint(1, k + 1, s)
    Y = np.concatenate((dummy_points, [x])).tolist()
    return Y
'''   
def R(xi, k, lam):
    b = random.choices([0, 1], weights=[1-lam, lam])[0]
    return xi if b == 0 else random.randint(1, k)
def M(xi, k, s, lam):
    xr = R(xi, k, lam)  
    return P(xr, k, s) 
'''
def TDSC(x, k, s_pure):
    sample_pure = P(x, k, s_pure)
    analyst_side_pure = A(sample_pure, k)
    return analyst_side_pure 

def TDSC2(x, k, s_pure): 
    data_size = np.size(x)
    dummy_point = np.random.randint(1, k+1, data_size * s_pure)
    noisy_data = np.append(x, dummy_point)
    noisy_frequency, _ = np.histogram(noisy_data, bins=k)

    return noisy_frequency
