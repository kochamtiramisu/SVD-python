random_state = 123456789012345678; # initial seed
# The initial 'random_state' has to be big for passing tests.
random_mask = 0xFFFFFFFFFFFFFFFF # max range
# A bigger 'random_mask' may result in better network weights while not losing speed (due to python typing)



# Returns a pseudorandom integer from 0 to random_mask (0 to 4'294'967'295)
# - Uses the xorshift algorythm
# - for FPGA this can be done faster using combinational logic instead of state machines
# non-slop
def random() -> int:
   global random_state
   random_state ^= random_state << 13
   random_state ^= random_state >> 17
   random_state ^= random_state << 5
   return random_state & random_mask;
   # Integers in python do not overflow, the masks '& 0xFFFFFFFF' trim the value. 
   
   
   
# Returns a pseudorandom float ranged (0,1] based on random().
# non-slop
RANDOM_MASK_INV_PLUS_ONE = 1.0/(random_mask+1) # precompute inverse to skip division and use multiplication instead. faster.
def random_uniform() -> float:
   return (random()+1)*RANDOM_MASK_INV_PLUS_ONE
   # '+0/+1' makes the theoretical range [0,1)
   # '+1/+1' makes the theoretical range (0,1]
   # '+1/+2' makes the theoretical range (0,1)
   # '+1/+0' may theoretically return >1
   
   

# Returns a random float centered around 0.0, range limited to [-6,6]
# - Based on the 'Central Limit Theorem' or 'Irwin-Hall approximation'.
# - Other approximations require approximating log() which is either lengthy or inaccurate.
# - '12' explanation [https://statproofbook.github.io/P/cuni-var.html]
# non-slop
RANGE_12 = range(12) # cache for speed
def random_gaussian() -> float:
    total = -6.0 # do it sooner for speed
    for _ in RANGE_12:
        total += random_uniform()
    return total



# - Kurtosis ~2.7 (flatter tails than gaussian) (Gaussian is ~2.9) this is better for neural network weight initialization.
# - Roughly x4 faster than random_gaussian() (~40ns now)
# - Needs scailing as it uses a 4-sum rather than a 12-sum.
#
# sqrt(3) / 256:
# sqrt(3) is 4-sum variance:
# 256 is for random_uniform() division skip:
RANDOM_GAUSSIAN_FAST_SCALE = 0.006765823467065927
# non-slop
def random_gaussian_fast(sigma:float=1.0) -> float:
    r = random() # non uniform
    # Split the 64-bit random() into 4 sub-numbers for speed:
    # For some reason the results are better when 8-bits than 16-bits:
    r1 = r & 0xFF
    r2 = (r>>8) & 0xFF
    r3 = (r>>16) & 0xFF
    r4 = (r>>24) & 0xFF
    # 8_bit_mean_avg = 127.5:
    # 127.5*4 = 510 which is the offset:
    return (r1+r2+r3+r4-510)*RANDOM_GAUSSIAN_FAST_SCALE*sigma


 
# - ISSUE: if 'RANDOM_MASK' of comparable size to 'delta' then the distribution becomes biased.
# non-slop
def random_ranged(min: float, max: float) -> float:
   delta = max - min
   if delta <= 0 or delta > random_mask:
      raise ValueError("Invalid range")
   r = random() % delta # limit range
   r = r + min # offset by min
   return r
    
    
    
    
    
    
    
    
    
