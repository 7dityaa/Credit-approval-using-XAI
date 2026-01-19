import json
import sys
import os

def convert_py_to_ipynb(py_file, ipynb_file):
    cells = []
    with open(py_file, 'r') as f:
        lines = f.readlines()

    current_cell = []
    for line in lines:
        if line.startswith('# %%'):
            if current_cell:
                cells.append({
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": current_cell
                })
                current_cell = []
        else:
            current_cell.append(line)
    
    if current_cell:
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": current_cell
        })

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.5"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    with open(ipynb_file, 'w') as f:
        json.dump(notebook, f, indent=4)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        py_file = sys.argv[1]
        ipynb_file = py_file.replace('.py', '.ipynb')
        convert_py_to_ipynb(py_file, ipynb_file)
        print(f"Converted {py_file} to {ipynb_file}")
