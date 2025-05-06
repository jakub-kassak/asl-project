import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from datetime import datetime
import argparse
import math

# Function to read the tracing data from a file
def read_data_from_file(file_path):
    with open(file_path, 'r') as file:
        data = file.read()
    return data


def structure_data(lines, marker=None):
    sections = []

    current_section = []
    for line in lines:
        if line == marker:
            if len(current_section) > 0:
                sections.append(current_section)
            current_section = []
        
        if line.startswith('0x'):  # Memory locations
            current_section.append(int(line, 16))
    
    if len(current_section) > 0:
        sections.append(current_section)
    return sections

# Main function to process the data and plot the heatmap
def plot_memory_heatmap(file_path):
    # Read data from the file
    data = read_data_from_file(file_path)

    # Split the data into lines
    lines = data.strip().split('\n')

    # Initialize an empty list to store the memory values
    size = int(lines[0][6:], 16)

    # Parse the data
    sections = structure_data(lines, "marker-dashes")

    for i, section in enumerate(sections):
        # Skip small non telling sections.
        if len(section) <= 3:
            continue

        # Count the frequency of each memory access
        memory_count = Counter(section)

        # Determine the grid size (2D grid)
        grid_size = math.ceil(math.sqrt(size))  # Assuming memory locations are in the range 0x0 to 0xF (for simplicity)

        # Create a grid to represent memory (16x16 or whatever the range is)
        memory_grid = np.zeros((grid_size, grid_size))

        # Fill the grid with the frequency of accesses
        for mem_location, count in memory_count.items():
            row, col = divmod(mem_location, grid_size)  # Convert memory address to row, column
            memory_grid[row, col] = count

        # Plotting the heatmap
        plt.figure(figsize=(10, 8))
        plt.imshow(memory_grid, cmap='coolwarm', interpolation='nearest', aspect='auto')

        # Add color bar and axis labels
        plt.colorbar(label="Access Frequency")
        plt.title(f"Heatmap of Memory Access Frequency of section {i+1}")
        plt.xlabel("Memory Location (Column)")
        plt.ylabel("Memory Location (Row)")

        # Display the plot

        curr_date = datetime.now()
        plt.savefig(
            f"out/heatmap_{i+1}_{curr_date}.png",
            format="png",
            dpi=200,
            bbox_inches="tight",
            pad_inches=0.2,
        )
        # plt.show()

# Argument parsing for file input
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate a heatmap of memory access frequencies.")
    parser.add_argument('file', type=str, help="The path to the tracing file.")
    args = parser.parse_args()

    # Plot the heatmap based on the input file
    plot_memory_heatmap(args.file)
