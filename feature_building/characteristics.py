#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dez 15 22:13:55 2024

@author: david
"""
import numpy as np

# Dictionary to map amino acids to their masses
amino_acid_mass = {
    'A': 71.07, 'R': 156.18, 'N': 114.08, 'D': 115.08,
    'C': 103.10, 'E': 129.12, 'Q': 128.13, 'G': 57.05,
    'H': 137.14, 'I': 113.15, 'L': 113.15, 'K': 128.17,
    'M': 131.19, 'F': 147.18, 'P': 97.12, 'S': 87.08,
    'T': 101.11, 'W': 186.21, 'Y': 163.18, 'V': 99.13
}


characteristics_names = ["rog", "mass", "mrad", "pol", "unpol"]


def rog(sequence, coordinates):
    if(len(sequence) == 0):
        return 0
    
    # Initialize variables for mass and center of mass
    total_mass = 0
    center_of_mass = np.array([0.0, 0.0, 0.0])
    masses = []

    coordinates = np.copy(coordinates)[:len(sequence)]

    # Calculate center of mass
    for index, coord in zip(sequence, coordinates):
        mass = amino_acid_mass[index]  # Get mass of amino acid
        masses.append(mass)
        total_mass += mass
        center_of_mass += np.array(coord) * mass
    

    center_of_mass /= total_mass  # Normalize to get center of mass
    masses = np.array(masses)

    # Calculate squared distances from each amino acid to the center of mass
    squared_distances = np.sum((coordinates - center_of_mass) ** 2, axis=1) * masses

    # Calculate radius of gyration
    radius_of_gyration = np.sqrt(np.sum(squared_distances) / total_mass)

    return radius_of_gyration


def total_mass(sequence, coordinates=None):
    # Calculate total mass
    mass = sum(amino_acid_mass[aa] for aa in sequence)

    return mass


def mean_radius(sequence, coordinates):
    coordinates = np.copy(coordinates)[:len(sequence)]
    # Convert coordinates to numpy array for easier manipulation
    coordinates = np.array(coordinates)
    coords_mean = np.mean(np.swapaxes(coordinates, 0, 1), axis=1)
    squared_distance_mean = np.mean(np.linalg.norm(coordinates - coords_mean, axis=1))
    if(np.isnan(squared_distance_mean)):
        return 0

    return squared_distance_mean


def polar_fraction(sequence, coordinates=None):
    # Define polar residues
    polar_residues = "RHKDE"

    # Count polar residues
    polar_count = sum(sequence.count(residue) for residue in polar_residues)

    # Calculate total residue count
    total_residues = len(sequence)

    # Calculate fraction of polar residues
    if total_residues > 0:
        polar_fraction = polar_count / total_residues
        return polar_fraction
    else:
        return -1


def unpolar_fraction(sequence, coordinates=None):
    # Define polar residues
    nonpolar_residues = "AVILMFYW"

    # Count non-polar residues
    nonpolar_count = sum(sequence.count(residue) for residue in nonpolar_residues)

    # Calculate total residue count
    total_residues = len(sequence)

    # Calculate fraction of non-polar residues
    if total_residues > 0:
        nonpolar_fraction = nonpolar_count / total_residues
        return nonpolar_fraction
    else:
        return 0


calc_functions = {
    'rog': rog,
    'mass': total_mass,
    'mrad': mean_radius,
    'polFrac': polar_fraction,
    'unpolFrac': unpolar_fraction
}
