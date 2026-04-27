from concurrent.futures import as_completed
import numpy as np

def R_dq(x_trans, k, q):
    x_trans = np.array(x_trans)
    return np.where(np.random.binomial(1, q, k) == 1, 1 - x_trans, x_trans).astype(int)
def R_flip(x_trans, k, s, q):
    
    result = np.empty((s + 1, k), dtype=int)
    result[0] = R_dq(x_trans, k, q)
    zero_vector = np.zeros(k, dtype=int)
    for j in range(s):
        result[j + 1] = R_dq(zero_vector, k, q)
    return result


def A_flip(sample_flip):
    return np.sum(sample_flip, axis=0)
    
def SP(x,k,s_flip,q):
    x_trans = np.zeros(k, dtype=int)
    x_trans[x - 1] = 1
    sample_flip = R_flip(x_trans, k, s_flip, q)
    analyst_side_flip = A_flip(sample_flip).astype(float)
    return analyst_side_flip

def SP2(x,k,s_flip,q): 
    noisy_samples = np.eye(k)[x-1]
    fake_user_matrix = np.zeros([np.size(x) * s_flip, k])
    noisy_samples = np.append(noisy_samples, fake_user_matrix, axis = 0)

    randoms = np.random.uniform(0, 1, size=noisy_samples.shape)
    mark = randoms < q
    noisy_samples[mark] = 1 - noisy_samples[mark]

    return noisy_samples
