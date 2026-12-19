import numpy as np

from qldpc_layout.code import BBCode


def test_x_and_z_stabilizers_commute():
    for code in BBCode.get_all_codes():
        # X/Z stabilizers commute when every overlap is even, not necessarily empty.
        assert not np.any((code.Hx @ code.Hz.T) % 2)
