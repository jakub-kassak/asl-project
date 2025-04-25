import subprocess
import random
import os
import sys


def generate_input_file(input: str, n: int, n_lines: int):
    with open(input, 'w') as f:
        f.write(f"d {n}\n")
        for _ in range(n_lines):
            for _ in range(n):
                f.write(random.choice('01'))
            f.write("\n")

def run_process(process: str, input: str, output: str | None = None) -> str:
    if output is None:
        result = subprocess.run([process, input], capture_output=True, text=True)
        return result.stdout
    else: 
        result = subprocess.run([process, input, output])


def compare_output_to_file(output: str, expected_file: str) -> bool:
    with open(expected_file, 'r') as f:
        expected = f.readlines()

    actual = [l+"\n" for l in output.strip().split("\n")]  
    ok = True

    if len(actual) != len(expected):
        print(f"files not same size.")
        ok = False

    for line in actual:
        if line not in expected:
            print(f"line not found: '{line}'")
            ok = False    

    for line in expected:
        if line not in actual:
            print(f"line not found: '{line}'")
            ok = False    

    return ok


def generate(process: str, input: str, output: str, n: int, n_lines: int):
    generate_input_file(input, n, n_lines)
    run_process(process, input, output)

def test(process: str, input: str, expected_file: str):
    output = run_process(process, input)
    ok = compare_output_to_file(output, expected_file)
    if ok:
        print("Got expected result")
    else:
        error_file = f"{expected_file}-bad"
        print(f"Different result, storing output to file {error_file}")
        with open(error_file, 'w') as f:
            f.write(output)

def main():
    if len(sys.argv) != 4:
        print("Usage: testing.py <mode: generate/test> <process> <tests_folder>")
        sys.exit(1)

    mode = sys.argv[1]
    process = sys.argv[2]
    tests_folder = sys.argv[3]

    if mode not in ["generate", "test"]:
        print("Invalid mode. Use 'generate' or 'test'.")
        sys.exit(1)

    if not os.path.isdir(tests_folder):
        print(f"Tests folder '{tests_folder}' does not exist.")
        sys.exit(1)

    input_file  = os.path.join(tests_folder, "dnf.in")
    output_file = os.path.join(tests_folder, "dnf.out")
    if mode == "generate":
        n = 10
        n_lines = 2**9
        generate(process, input_file, output_file, n, n_lines)

    if mode == "test":
        test(process, input_file, output_file)

if __name__ == "__main__":
    main()