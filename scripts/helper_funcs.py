import numpy as np
import pandas as pd

##### Functions for day 1's lab sessions #####
def generate_wages_data(n=100000, seed=2026, show_ability=False, randomized_treatment=False):
    """
    Generate a dataset for a simple causal inference example.

    The ability variable is drawn from a standard normal distribution, 
    and the treatment assignment is determined by a logistic function of the ability. 

    The potential outcomes are generated based on the ability and a random noise term.

    The effect of the treatment is also a function of the ability, 
    allowing for heterogeneous treatment effects.
    
    Parameters
    ----------
    n : int
        Number of samples to generate.
    seed : int
        Random seed for reproducibility.
    show_ability : bool
        If True, include the latent ability variable in the returned DataFrame.
    randomized_treatment : bool
        If True, treatment assignment is randomized (50% chance for each individual).

    Returns
    -------
    full_data : pd.DataFrame
        A DataFrame containing the full dataset with columns:
        - 'ability': latent ability variable
        - 'degree': treatment assignment (0 or 1)
        - 'Y0': potential outcome under control
        - 'Y1': potential outcome under treatment
        - 'effect': individual treatment effect
        - 'log_wage': observed outcome based on treatment assignment

    data_for_analyst : pd.DataFrame
        A DataFrame containing only the observed data for analysis with columns:
        - 'degree': treatment assignment (0 or 1)
        - 'log_wage': observed outcome based on treatment assignment
    """    

    rng = np.random.default_rng(seed)

    ability = rng.normal(size=n) ## This helps us create a biased treatment assignment / observation table.

    D = (rng.random(n) < 1 / (1 + np.exp(-ability))).astype(int)
    if randomized_treatment:
        D = rng.integers(0, 2, size=n)
        # np.random.shuffle(D)  # Randomly shuffle the treatment assignment
        # D = (rng.random(n) < 0.5).astype(int)

    Y0 = 2 + 0.30 * ability + rng.normal(scale=0.5, size=n)
    effect = 0.30 + 0.10 * ability
    Y1 = Y0 + effect
    Y = Y0 + (Y1 - Y0) * D

    ## absolute full data for reference only
    # full_data = pd.DataFrame({"ability": ability, "degree": D, "Y0": Y0, "Y1": Y1, 
    #                           "effect": effect, "log_wage": Y})

    if show_ability:
        full_data = pd.DataFrame({"ability": ability, "degree": D, "Y0": Y0, "Y1": Y1, "log_wage": Y})
    else:
        full_data = pd.DataFrame({"degree": D, "Y0": Y0, "Y1": Y1, "log_wage": Y})

    data_for_analyst = full_data[["degree", "log_wage"]].copy()

    return full_data, data_for_analyst

def generate_schooling_data(n=100000, seed=2026, show_ability=False,
                            return_rng=False):
    """
    Generate a dataset for a simple causal inference example related to schooling.

    The equations are:

    $$S_i = 12 + 2A_i + u_i$$

    $$Y_i = 1 + 0.08S_i + 0.30A_i + epsilon_i$$

    Parameters
    ----------
    n : int
        Number of samples to generate.
    seed : int
        Random seed for reproducibility.
    show_ability : bool
        If True, include the latent ability variable in the returned DataFrame.
    return_rng : bool
        If True, return the random number generator object for reproducibility.
    
    Returns
    -------
    school_data : pd.DataFrame
        A DataFrame containing the generated dataset with columns:
        - 'years_in_school': years of schooling
        - 'log_wage': observed outcome
    """

    rng = np.random.default_rng(seed)

    ability = rng.normal(size=n) ## This helps us create a biased treatment assignment / observation table.

    u = rng.normal(scale=1.5, size=n)
    eta = rng.normal(scale=0.5, size=n)
    S = np.rint(12 + 2 * ability + u).astype(int)
    Y_school = 1 + 0.08 * S + 0.30 * ability + eta

    if show_ability:
        school_data = pd.DataFrame({"ability": ability, "years_in_school": S, "log_wage": Y_school})
    else:
        school_data = pd.DataFrame({"years_in_school": S, "log_wage": Y_school})

    if return_rng:
        return school_data, rng
    else:
        return school_data

def generate_job_data(n=100000, seed=2026):
    """
    Generate a dataset for a simple causal inference example related to schooling and job outcomes.

    The equations are:
    $$S_i = 12 + 2A_i + u_i$$
    $$J_i = 0.35(S_i - 12) + 0.60A_i + v_i$$
    $$Y_i = 1 + 0.05S_i + 0.40J_i + 0.30A_i + epsilon_i$$     

    Parameters
    ----------
    n : int
        Number of samples to generate.
    seed : int
        Random seed for reproducibility.
    
    Returns
    -------
    job_data : pd.DataFrame
        A DataFrame containing the generated dataset with columns:
        - 'ability': latent ability variable
        - 'years_in_school': years of schooling
        - 'professional_job': binary indicator of professional job status
        - 'Y': observed outcome
    """

    # school_data, rng = generate_schooling_data(n=n, seed=seed, show_ability=True, return_rng=True)
    # S = school_data["years_in_school"]
    # ability = school_data["ability"]

    rng = np.random.default_rng(seed)
    ability = rng.normal(size=n)
    u = rng.normal(scale=1.5, size=n)
    S = np.rint(12 + 2 * ability + u).astype(int)

    job_noise = rng.normal(size=n)
    professional_job = (0.35 * (S - 12) + 0.60 * ability + job_noise > 0).astype(int)
    Y_with_job_path = 1 + 0.05 * S + 0.40 * professional_job + 0.30 * ability + rng.normal(scale=0.5, size=n)
    job_data = pd.DataFrame({"ability": ability, "years_in_school": S, "log_wage": Y_with_job_path, "professional_job": professional_job})

    return job_data

##### Functions for day 2's lab sessions #####
def _generate_iv_population(n, seed):
    rng = np.random.default_rng(seed)
    ability = rng.normal(size=n)
    u = rng.normal(scale=1.5, size=n)
    epsilon = rng.normal(scale=0.5, size=n)
    S0 = np.clip(np.rint(12 + 2 * ability + u).astype(int), 4, 20)
    effect_per_year = 0.08 + 0.03 * ability
    return rng, ability, epsilon, S0, effect_per_year


def generate_iv_data(n=100000, seed=2026, show_ability=False):
    """Generate the first scholarship-lottery dataset for an IV example."""
    rng, ability, epsilon, S0, effect_per_year = _generate_iv_population(n, seed)

    complier = (ability >= np.quantile(ability, 0.75)).astype(int)
    Z = rng.integers(0, 2, size=n)
    S1 = S0 + 2 * complier
    S = S0 + (S1 - S0) * Z
    Y = 1 + effect_per_year * S + 0.30 * ability + epsilon

    full_data = pd.DataFrame({
        "ability": ability,
        "complier": complier,
        "effect_per_year": effect_per_year,
        "Z": Z,
        "S0": S0,
        "S1": S1,
        "S": S,
        "log_wage": Y,
    })
    if not show_ability:
        full_data = full_data.drop(columns="ability")

    data_for_analyst = full_data[["Z", "S", "log_wage"]].copy()
    return full_data, data_for_analyst


def generate_iv_data_second_lottery(n=100000, seed=2026, show_ability=False):
    """Generate a second lottery for a different group in the same population."""
    _, ability, epsilon, S0, effect_per_year = _generate_iv_population(n, seed)

    complier2 = (ability <= np.quantile(ability, 0.25)).astype(int)
    Z2 = np.random.default_rng(seed + 1).integers(0, 2, size=n)
    S2 = S0 + 2 * complier2 * Z2
    Y2 = 1 + effect_per_year * S2 + 0.30 * ability + epsilon

    full_data = pd.DataFrame({
        "ability": ability,
        "complier2": complier2,
        "effect_per_year": effect_per_year,
        "Z2": Z2,
        "S0": S0,
        "S2": S2,
        "log_wage_2": Y2,
    })
    if not show_ability:
        full_data = full_data.drop(columns="ability")

    data_for_analyst = full_data[["Z2", "S2", "log_wage_2"]].copy()
    return full_data, data_for_analyst
