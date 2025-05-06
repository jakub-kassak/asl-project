# For the new representation we need to do a lot of index work.
# To verify that it is correct, I use this script.
import math

n = 20
binom = []

for i in range(n+1):
    binom.append([1])
    for j in range(i-1):
        binom[i].append(binom[i-1][j] + binom[i-1][j+1])
    if i > 0:
        binom[i].append(1)
    print(binom[i])

def block_idx(term):
    if len(term) == 0:
        return 0

    if term[0] == '-':
        n = len(term)
        k = len(list(filter(lambda c: c == '-', term)))
        if n == k:
            return 0
        return binom[n-1][k] + block_idx(term[1:])
    else:
        return block_idx(term[1:])
    

def block_idx_inv(n, k, index):
    print(n, k, index)
    if k == 0:
        if index > 0:
            print(f"bad index k: {index}")
        return "0"*n
        
    if n == k:
        if index > 0:
            print(f"bad index: {index}")
        return "-"*n

    if binom[n-1][k] <= index:
        return "-" + block_idx_inv(n-1, k-1, index-binom[n-1][k])
    else:
        return "0" + block_idx_inv(n-1, k, index)

def idx(term):
    bi = block_idx(term)
    binary = term.replace('-', '')
    if binary == '':
        return bi
    return bi * (2**len(binary)) + int(binary, 2)


def idx_inv(n, k, index):
    internal = index % (2**(n-k))
    binary = f"{internal:b}"
    binary = list("0"*(n-k-len(binary)) + binary)
    block = list(block_idx_inv(n, k, index // (2**(n-k))))

    c = 0
    for i in range(n):
        if block[i] != "-":
            block[i] = binary[c]
            c += 1
    return ''.join(block)

def test(n, k, printing=False):
    if printing:
        print(f"test({n}, {k})")
    
    failed = False
    for index in range(binom[n][k] * 2**(n-k)):
        term = idx_inv(n, k, index)
        in2  = idx(term)

        if index != in2:
            print(f"NOT MATCHING should be: {index} got: {in2}")
            failed = True
        
        if index != in2 or printing:
            print(f"{index}: {term}")
    
    if not failed:
        print("OK")

def block_count(n, dashes):
    if dashes > n:
        return 0
    return binom[n][dashes]

def iterate(n):
    for dashes in range(n):
        # index of newly added dash.
        for i in range(dashes, n):
            inner_block_count = block_count(i, dashes)

            for inner_block in range(inner_block_count):
                block = block_count(i, dashes+1) + inner_block
                body_size = 2**(n-1-dashes)

                for internal in range(body_size):
                    lower_internal = internal % 2**(i-dashes)
                    split_internal = (internal - lower_internal)*2 + lower_internal

                    print(f"creating {idx_inv(n, dashes+1, block*body_size + internal)}")
                    print(f"from(0): {idx_inv(n, dashes, inner_block * body_size*2 + split_internal)}")
                    print(f"from(1): {idx_inv(n, dashes, inner_block * body_size*2 + split_internal + 2**(i-dashes))}")

# All terms that are equivalent, but with one less dash.
def subterms(term):
    n = len(term)

    print(term)
    term_array = list(term)
    count = 0
    for i_m in range(n):
        i = n-1-i_m
        if term_array[i] == '-':
            term_array[i] = '0'
            zero = ''.join(term_array)
            term_array[i] = '1'
            one  = ''.join(term_array)
            term_array[i] = '-'
            count += 1
            print(f"{count}: {zero}, {one}")
    

test(10, 0)
test(10, 3)
test(10, 10)

test(5, 3, printing=True)

iterate(10)

# Proportions of bandwidth
for i in range(n+1):
    print(f"{i}: {binom[n][i] * 2**(n-i)}\t{math.log(binom[n][i] * 2**(n-i) / 3**n)}")

print("Subterm logic:")
subterms("0--0-")


print("Testing block_inv")

for i in range(10):
    print(block_idx_inv(5, 3, i))