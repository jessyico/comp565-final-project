import numpy as np


def viprs(beta_marg, R, N, block_of_snp, h2=0.6, max_cycles=200, tolerance=1e-6):
    """
    Adapted Assignment 1 VIPRS implementation

    Uses a spike-and-slab prior with mean-field
    variational inference and block-wise LD updates

    Returns posterior mean SNP effects: gamma * mu
    """

    # Format inputs
    beta_marg = np.asarray(beta_marg, dtype=float).reshape(-1)
    R = np.asarray(R, dtype=float)
    block_of_snp = np.asarray(block_of_snp)
    N = float(N)

    M = len(beta_marg)

    # Precompute indices and LD for each independent block
    blocks = []

    for block in np.unique(block_of_snp):
        idx = np.where(block_of_snp == block)[0]
        R_block = R[np.ix_(idx, idx)]
        blocks.append((idx, R_block))

    # Initialize posterior estimates
    mu = np.zeros(M)
    tau_star = np.ones(M)
    gamma = np.full(M, 0.01)

    # Initialize hyperparameters
    # Initialize hyperparameters
    tau_e = 1.0 / (1.0 - h2)   # residual variance = 1 - h2 for a standardized phenotype
    pi = 0.01

    # Prior expected genetic variance approximately h2
    tau_beta = M * pi / h2

    # Initial SNP effect size
    expected_beta = gamma * mu

    for cycle in range(max_cycles):

        old_beta = expected_beta.copy()

        # EXPECTATION STEP -- update variational parameters
        for idx, R_block in blocks:

            # Extract marginal effects and LD matrix in block
            beta_block = beta_marg[idx]

            # Expected SNP effects in block
            w_block = expected_beta[idx].copy()

            for local_j, j in enumerate(idx):

                r_jj = R_block[local_j, local_j]

                # Posterior precision
                tau_star[j] = (
                    tau_e * N * r_jj + tau_beta
                )

                # Posterior mean
                expected_no_j = w_block.copy()
                expected_no_j[local_j] = 0.0

                mu[j] = (
                    N * tau_e / tau_star[j]
                    * (
                        beta_block[local_j] - np.sum( expected_no_j * R_block[:, local_j])
                    )
                )

                # Log posterior odds
                u_j = (
                    np.log(pi / (1 - pi)) + 0.5 * np.log(tau_beta / tau_star[j]) + 0.5 * tau_star[j] * mu[j] ** 2
                )

                # Posterior inclusion probability
                if u_j >= 0:
                    gamma[j] = 1.0 / (1.0 + np.exp(-u_j))
                else:
                    exp_u = np.exp(u_j)
                    gamma[j] = exp_u / (1.0 + exp_u)

                gamma[j] = np.clip(gamma[j], 1e-8, 1 - 1e-8)

                # Update expected SNP effect
                w_block[local_j] = gamma[j] * mu[j]

            expected_beta[idx] = w_block

        # MAXIMIZATION STEP -- update hyperparameters
        
        # Update tau beta
        tau_beta = (
            np.sum(gamma) / np.sum(gamma * (mu**2 + 1.0 / tau_star))
        )

        pi = np.clip(np.sum(gamma / M), 1e-6, 1 - 1e-6)

        # Convergence check
        change = np.linalg.norm(expected_beta - old_beta)
        scale = np.linalg.norm(old_beta) + 1e-8

        if change / scale < tolerance:
            break

    return expected_beta