import numpy as np
from algorithms.tdsc import TDSC2
from algorithms.sp import SP2
from algorithms.tdsc import A
import math

#range query
def PP(x,v):
    return sum(x[:v])
def rangequery(x,i,alpha):
    return PP(x,i+alpha)-PP(x,i)
def rangequery_diff(x,x_hat,alpha):
    i =  np.random.randint(0, len(x) - alpha - 1)
    return abs(rangequery(x,i,alpha) - rangequery(x_hat,i,alpha))

#quantiles
def quantiles(x, beta):
    q = 0
    i = 1
    while q <= beta:
        q += x[i-1]
        i += 1
    return i-2  #i-2
def quantiles_diff(x,x_hat):
    measure = 0
    # B = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    B = [0.05, 0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95]
    for b in B:
        measure += (abs(quantiles(x,b) - quantiles(x_hat,b)))
        
    return measure/19
#----------------------------calibration function-------------------------------#
#calibration function: input frequency vector, output frequency vector
def calibrate(est_dist,n ):
    estimates = np.copy(est_dist)
    while (np.fabs(sum(estimates) - n) > 1) or (estimates < 0).any():
        estimates[estimates < 0] = 0
        total = sum(estimates)
        mask = estimates > 0
        diff = (n - total) / sum(mask)
        estimates[mask] += diff
    return estimates

#----------------------------Frequency Spreading-----------------------------------#
#Expand short vectors into long frequency vectors
def expand(z,k,fixed_bin):  
    l = fixed_bin / k
    z = z / l
    result_vector = np.repeat(z, l)
    return result_vector



#----------------------------Classify each element of the dataset-------------------------------#
def classify(local_data,k,n,fixed_bin_num):
    #compute minimum{(x-min)/[(max-min)/bins]+1,bins}  x=local_data  bins = k,fixed_bin[index]
    #compute max-min
    max_data = np.max(local_data) 
    min_data = np.min(local_data) 
    diff_data = max_data - min_data 
    #compute [(max-min)/bins]
    bin_width_k = diff_data / k 
    bin_width_fixed = diff_data / fixed_bin_num 
    #compute (x-min)
    min_data_vec = np.full(n,min_data) 
    diff_vec = local_data - min_data_vec 
    #compute final results
    willbe_dis_dis  = np.minimum((diff_vec/ bin_width_k).astype(int)+1, k)  
    true_dis = np.minimum((diff_vec/ bin_width_fixed).astype(int)+1, fixed_bin_num)
    return willbe_dis_dis,true_dis

#----------------------------pure&flip algorithm execution-------------------------------#
def frequency_cul(k, s_pure, s_flip, q, willbe_dis_dis,n):#Input counts, output the perturbed frequency 
    z_pure = np.zeros(k)
    z_flip = np.zeros(k)
    
    # generate dummy points
    #analyst_side_pure_batch = np.array([TDSC(x, k, s_pure) for x in willbe_dis_dis])
    #analyst_side_flip_batch = np.array([SP(x, k, s_flip, q) for x in willbe_dis_dis])
    z_pure = TDSC2(willbe_dis_dis, k, s_pure)
    analyst_side_flip_batch = SP2(willbe_dis_dis, k, s_flip, q)
    

    #z_pure_why = np.sum(analyst_side_pure_batch, axis=0)
    z_flip = np.sum(analyst_side_flip_batch, axis=0)
    #print(z_pure)
    #print(z_pure_why)

    z_pure = z_pure / n - s_pure / k
    z_flip = z_flip / (n * (1 - 2 * q)) - ((s_flip + 1) * q) / (1 - 2 * q)
    return z_pure, z_flip

def parameter_setting(k,epsilon,n):
    
    delta_flip = delta_pure = 1e-5 #(0,0.2907]#delta
    epsilon_flip = epsilon_pure = epsilon #epsilon
    s_pure = int(( (14*k*np.log(2/delta_pure)) / (epsilon_pure * epsilon_pure)+1)/n) +1 
    s_flip = 132*(((np.exp(epsilon_flip)+1)/(np.exp(epsilon_flip)-1))**2)*np.log(4/delta_flip)/(5*n)
    s_flip = math.ceil(s_flip) 

    a = 33*(((np.exp(epsilon_flip)+1)/(np.exp(epsilon_flip)-1))**2)*np.log(4/delta_flip)/(5*n*s_flip)
    q = 0.5 - math.sqrt(1/4-a)
    if q < np.log(20*k)/(n*s_flip+n) and np.log(20*k)/(n*s_flip+n)<0.5:
        q = np.log(20*k)/(n*s_flip+n)
 
    return q,s_pure,s_flip

def execute_algorithm(k,epsilon,local_data,n,fixed_bin_num):
    
    willbe_dis_dis,true_dis = classify(local_data,k,n,fixed_bin_num)
    
    q,s_pure,s_flip = parameter_setting(k,epsilon,n)
    z_pure, z_flip = frequency_cul(k, s_pure, s_flip, q, willbe_dis_dis,n)
    z_pure = calibrate(z_pure*n,n)/n  
    z_flip = calibrate(z_flip*n,n)/n  
    z_pure = expand(z_pure,k,fixed_bin_num) 
    z_flip = expand(z_flip,k,fixed_bin_num) 
    
    # freq_true = [a/n for a in A(true_dis,fixed_bin_num)]
    freq_true, _ = np.histogram(local_data, bins=fixed_bin_num)
    freq_true = freq_true / n
    # print("true freq", freq_true)
    return z_pure,z_flip,freq_true,s_pure,s_flip
