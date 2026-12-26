"""Everything topics 1 and 2 take from the project code. No other module knows where that code is."""

from study.folders import PROJECT, use_code

use_code(PROJECT)

from config import (APPROVE_MAX_BLOCK_RATE_CHANGE, APPROVE_MAX_PRECISION_DROP, APPROVE_MAX_RECALL_DROP,  # noqa: E402
                    APPROVE_MIN_PR_AUC_GAIN, RETRAIN_MIN_NEW_FRAUD, RETRAIN_MIN_NEW_LABELS)
from fraudops_drift_report import (DEFAULT_MINIMUM_RECALL_FRAUD, DEFAULT_MINIMUM_ROWS, PSI_CAUTION,  # noqa: E402
                                   band_edges, bin_edges, psi)
from preprocessing import features, silver  # noqa: E402
from training.candidates import make_candidate  # noqa: E402
from training.evaluate import approve, approve_checks, policy_metrics  # noqa: E402

__all__ = ['APPROVE_MAX_BLOCK_RATE_CHANGE', 'APPROVE_MAX_PRECISION_DROP', 'APPROVE_MAX_RECALL_DROP',
           'APPROVE_MIN_PR_AUC_GAIN', 'DEFAULT_MINIMUM_RECALL_FRAUD', 'DEFAULT_MINIMUM_ROWS', 'PSI_CAUTION',
           'RETRAIN_MIN_NEW_FRAUD', 'RETRAIN_MIN_NEW_LABELS', 'approve', 'approve_checks', 'band_edges', 'bin_edges',
           'features', 'make_candidate', 'policy_metrics', 'psi', 'silver']
