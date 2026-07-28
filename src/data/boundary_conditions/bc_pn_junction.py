import torch

def pn_boundary_condition(x):
    """
    Returns the boundary values for a 1D PN junction.
    """
    #these values are examples for now 

    ni_cm3 = 1.0e10 #cm-3
    NA_cm3 = 1.0e16 #cm-3
    ND_cm3 = 1.0e16 #cm-3
    L = 1e-6 #m
    Vbi = 0.7 #placeholder

    #reference concentration
    Nref = 1e16

    #electrostatic potential (V)
    phi_left = 0.0
    phi_right = Vbi

    #electron concentration (cm-3)
    n_left = (ni_cm3**2/NA_cm3)/Nref
    n_right = (ND_cm3)/Nref

    #hole concentration
    p_left = NA_cm3/Nref
    p_right = (ni_cm3**2/ND_cm3)/Nref

    return {
        "phi_left": phi_left,
        "phi_right": phi_right,
        "n_left": n_left,
        "n_right": n_right,
        "p_left": p_left,
        "p_right": p_right,
    }