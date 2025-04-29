import pandas as pd
import matplotlib.pyplot as plt

def plot_min_time_by_impl(csv_path: str):
    # Read CSV
    df = pd.read_csv(csv_path)
    
    # Normalize time column: strip 'ns', convert to float (microseconds)
    df['time'] = df['time'].str.rstrip('ns').astype(float) / 1e9
    
    # Group by implementation and n, taking the minimum time
    grp = df.groupby(['impl', 'n'], as_index=False)['time'].min()
    
    # Plot one line per implementation
    plt.figure(figsize=(7,5))
    for impl, sub in grp.groupby('impl'):
        plt.plot(sub['n'], sub['time'], marker='o', label=impl)
    
    plt.yscale('log')
    plt.xlabel('n')
    plt.ylabel('Min time (seconds, log scale)')
    plt.title('Runtime by Implementation')
    plt.grid(True, which='both', ls='--', lw=0.5)
    plt.legend(title='impl')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} data.csv")
        sys.exit(1)
    plot_min_time_by_impl(sys.argv[1])
