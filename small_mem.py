S = set()


def f2(idx, prev):
    if idx < 0:
        return
    for i in range(idx, -1, -1):
        num = prev | (1 << i)
        if num in S:
            raise Exception()
        S.add(num)
        f2(i-1, num)


def main():
    for n in range(1, 20):
        S.clear()
        S.add(0)
        f2(n-1, 0)
        S2 = set(range(1 << (n)))
        if S != S2:
            raise Exception()


if __name__ == "__main__":
    main()
