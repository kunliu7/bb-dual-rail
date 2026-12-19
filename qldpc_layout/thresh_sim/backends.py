"""Historical Fig. 14 memory models. Durations are in microseconds."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, override

import numpy as np
import stim


@dataclass(frozen=True)
class SotaHardware:
    p1: float = 0.00009  # SWS paper, Table III
    p_flip_bef_meas: float = 0.00023  # SWS paper, Table III
    # transmon
    T1t: float = 70  # SWS paper, Table II
    T2t: float = 122  # T2 Echo, derived from SWS paper, Table II, T_1 and T_phi
    # cavity
    T1c: float = 500  # SWS paper, Table II, average of control and target qubits
    # dual-rail
    t_det: float = 1.8  # graaf_mid-circuit_2024
    e_det: float = 0.005  # false positive rate, graaf_mid-circuit_2024

    # specific gates
    t_CD: float = 1
    t_SWAP: float = 0.2  # SWS paper, Table III
    t_SWS: float = 0.5  # SWS paper
    t_CX: float = 0.08  # 80 ns
    p_CX: float = 0.001
    t_CX_cross_layer: float = 0.08
    p_CX_cross_layer: float = 0.001


SOTA_HW = SotaHardware()


class BaseBackend(ABC):
    def __init__(
        self,
        p1: float = 0.0,
        p_flip_bef_meas: float = 0.0,
    ):
        self.p1 = p1
        self.p_flip_bef_meas = p_flip_bef_meas

    def apply_depol1_err(self, c: stim.Circuit, uids: list[int]):
        if np.isclose(self.p1, 0):
            return
        c.append("DEPOLARIZE1", uids, self.p1)

    @abstractmethod
    def apply_depol2_err(self, c: stim.Circuit, uid_pair: tuple[int, int], dist: int, dur: int):
        """Apply two-qubit depolarizing error to the given qubits for the given duration
        and distance. The definition of distance and duration depends on the backend.
        """
        ...

    def apply_flip_before_meas(self, c: stim.Circuit, uids: list[int], meas_basis_type: str):
        if np.isclose(self.p_flip_bef_meas, 0):
            return
        # Historical behavior preserved for both check types. See KNOWN_ISSUES.md.
        c.append("Z_ERROR", uids, self.p_flip_bef_meas)

    @abstractmethod
    def apply_effective_idle_err(self, c: stim.Circuit, uids: list[int], dur: int):
        """Apply effective idle error to the given qubits for the given duration.
        The `dur` is in unit of `t_BS` of one-way trip. The actual duration depends on the backend.
        """
        ...

    @abstractmethod
    def to_dict(self) -> dict: ...

    @abstractmethod
    def get_p_CNOT_effective(self, dur: int) -> float: ...

    @staticmethod
    @abstractmethod
    def get_SOTA_backend() -> "BaseBackend": ...

    @abstractmethod
    def get_full_trip_dur(self, n_SWAPs_1way: int) -> float: ...


class SWSv2Backend(BaseBackend):
    """Swap-Wait-Swap with erasure detection, Figs. 12–14."""

    def __init__(
        self,
        p1: float = 0.0,
        p_flip_bef_meas: float = 0.0,
        t_SWS: float = 0.0,
        t_SWAP: float = 0.0,
        t_det: float = 0.0,
        e_det: float = 0.0,
        T1c: float = float("inf"),
        T1dr: float = float("inf"),
        T1cpl: float = float("inf"),
    ) -> None:
        super().__init__(p1, p_flip_bef_meas)
        self.t_SWS = t_SWS
        self.t_SWAP = t_SWAP
        self.t_det = t_det
        self.e_det = e_det
        self.T1c = T1c
        self.T1dr = T1dr
        self.T1cpl = T1cpl

        self.residual_paulis_ctrl_nn = [2.8e-6, 0, 0.039e-2]
        self.residual_paulis_trgt_nn = [0.5e-6, 0, 0.0112e-2]

    def get_full_trip_dur(self, n_SWAPs_1way: int) -> float:
        return 2 * self.t_SWAP * (n_SWAPs_1way + 1) + self.t_SWS + self.t_det

    def _get_p_photon_loss_of_ctrl(self, n_SWAPs_1way: int) -> float:
        """why t_SWS/2: assume 1. Control is always check qubits and 2. Checks are initialized in + state.
        So photon loss is 'distributed over two cavities'."""
        cav_dur = self.get_full_trip_dur(n_SWAPs_1way) - self.t_SWS / 2
        p_loss_at_cavity = 1 - np.exp(-cav_dur / self.T1c)
        p_loss_at_coupler = 1 - np.exp(-self.t_SWS / 2 / self.T1cpl)
        return p_loss_at_cavity + p_loss_at_coupler

    def _get_p_photon_loss_of_trgt(self, n_SWAPs_1way: int) -> float:
        cav_dur = self.get_full_trip_dur(n_SWAPs_1way)
        p_loss_at_dr = 1 - np.exp(-cav_dur / self.T1c)
        return p_loss_at_dr

    def _get_residual_pauli_sum(self, n_SWAPs_1way: int) -> float:
        """Table III in SWS paper"""
        residual_paulis_ctrl = self._get_residual_pauli_ctrl(n_SWAPs_1way)
        residual_paulis_trgt = self._get_residual_pauli_trgt(n_SWAPs_1way)
        return sum(residual_paulis_ctrl) + sum(residual_paulis_trgt)

    def _get_residual_pauli_ctrl(self, n_SWAPs_1way: int) -> tuple[float, float, float]:
        """Table III in SWS paper"""
        t_travel = self.get_full_trip_dur(n_SWAPs_1way) - self.t_SWS
        residual_paulis_ctrl = [0.0] * 3
        residual_paulis_ctrl[0] = self.residual_paulis_ctrl_nn[0] + 1 - np.exp(-t_travel / (520 * 1000))
        residual_paulis_ctrl[2] = self.residual_paulis_ctrl_nn[2] + 1 - np.exp(-t_travel / (4 * 1000))
        return (residual_paulis_ctrl[0], residual_paulis_ctrl[1], residual_paulis_ctrl[2])

    def _get_residual_pauli_trgt(self, n_SWAPs_1way: int) -> tuple[float, float, float]:
        """Table III in SWS paper"""
        t_travel = self.get_full_trip_dur(n_SWAPs_1way) - self.t_SWS
        residual_paulis_trgt = [0] * 3
        residual_paulis_trgt[0] = self.residual_paulis_trgt_nn[0] + 1 - np.exp(-t_travel / (1100 * 1000))
        residual_paulis_trgt[2] = self.residual_paulis_trgt_nn[2] + 1 - np.exp(-t_travel / (4.8 * 1000))
        return (residual_paulis_trgt[0], residual_paulis_trgt[1], residual_paulis_trgt[2])

    def apply_depol2_err(self, c: stim.Circuit, uid_pair: tuple[int, int], dist: int, dur: int):
        p_photon_loss_ctrl = self._get_p_photon_loss_of_ctrl(dur)
        p_photon_loss_trgt = self._get_p_photon_loss_of_trgt(dur)
        p_flag_ctrl = p_photon_loss_ctrl + self.e_det
        p_flag_trgt = p_photon_loss_trgt + self.e_det
        if not np.isclose(p_photon_loss_ctrl, 0):
            c.append("HERALDED_ERASE", uid_pair[0], p_flag_ctrl)
        if not np.isclose(p_photon_loss_trgt, 0):
            c.append("HERALDED_ERASE", uid_pair[1], p_flag_trgt)

        residual_paulis_ctrl = self._get_residual_pauli_ctrl(dur)
        residual_paulis_trgt = self._get_residual_pauli_trgt(dur)
        c.append("PAULI_CHANNEL_1", uid_pair[0], np.array(residual_paulis_ctrl) * (1 - p_flag_ctrl))
        c.append("PAULI_CHANNEL_1", uid_pair[1], np.array(residual_paulis_trgt) * (1 - p_flag_trgt))

    @override
    def apply_effective_idle_err(self, c: stim.Circuit, uids: list[int], dur: int):
        # since target qubits are idle during CZ, it is also decoherence error during idling
        p_flag = self._get_p_photon_loss_of_trgt(dur)
        if not np.isclose(p_flag, 0):
            c.append("HERALDED_ERASE", uids, p_flag)

    @override
    def get_p_CNOT_effective(self, n_SWAPs_1way: int) -> float:
        p_loss_ctrl = self._get_p_photon_loss_of_ctrl(n_SWAPs_1way)
        p_loss_trgt = self._get_p_photon_loss_of_trgt(n_SWAPs_1way)
        p_total_pauli = self._get_residual_pauli_sum(n_SWAPs_1way)
        p_total = p_loss_ctrl + p_loss_trgt + p_total_pauli + self.e_det
        return p_total

    @override
    def to_dict(self) -> dict:
        return {
            "p1": self.p1,
            "p_flip_bef_meas": self.p_flip_bef_meas,
            "t_SWS": self.t_SWS,
            "t_SWAP": self.t_SWAP,
            "t_det": self.t_det,
            "e_det": self.e_det,
            "T1c": self.T1c,
            "T1dr": self.T1dr,
            "T1cpl": self.T1cpl,
        }

    @staticmethod
    def get_SOTA_backend() -> "SWSv2Backend":
        backend = SWSv2Backend(
            p1=SOTA_HW.p1,
            p_flip_bef_meas=SOTA_HW.p_flip_bef_meas,
            t_SWS=SOTA_HW.t_SWS,
            t_SWAP=SOTA_HW.t_SWAP,
            t_det=SOTA_HW.t_det,
            e_det=SOTA_HW.e_det,
            T1c=SOTA_HW.T1c,
            T1dr=SOTA_HW.T1c,
            T1cpl=SOTA_HW.T1t,  # cpl is a transmon
        )
        return backend

    @staticmethod
    def get_SOTA_backend_with_replace(replace_dict: dict[str, Any]) -> "SWSv2Backend":
        backend = SWSv2Backend.get_SOTA_backend()
        for key, value in replace_dict.items():
            assert hasattr(backend, key), f"Key {key} not found in {backend}"
            setattr(backend, key, value)
        return backend


class SWSwoDetv2Backend(BaseBackend):
    """SWAP-wait-SWAP backend without erasure detection."""

    def __init__(
        self,
        p1: float = 0.0,
        p_flip_bef_meas: float = 0.0,
        t_SWS: float = 0.0,
        t_SWAP: float = 0.0,
        T1c: float = float("inf"),
        T1dr: float = float("inf"),
        T1cpl: float = float("inf"),
    ) -> None:
        super().__init__(p1, p_flip_bef_meas)
        self.t_SWS = t_SWS
        self.t_SWAP = t_SWAP
        self.T1c = T1c
        self.T1dr = T1dr
        self.T1cpl = T1cpl

        self.residual_paulis_ctrl_nn = [2.8e-6, 0, 0.039e-2]
        self.residual_paulis_trgt_nn = [0.5e-6, 0, 0.0112e-2]

    def get_full_trip_dur(self, n_SWAPs_1way: int) -> float:
        return 2 * self.t_SWAP * (n_SWAPs_1way + 1) + self.t_SWS

    def _get_p_photon_loss_of_ctrl(self, n_SWAPs_1way: int) -> float:
        cav_dur = self.get_full_trip_dur(n_SWAPs_1way) - self.t_SWS / 2
        p_loss_at_cavity = 1 - np.exp(-cav_dur / self.T1c)
        p_loss_at_coupler = 1 - np.exp(-self.t_SWS / 2 / self.T1cpl)
        return p_loss_at_cavity + p_loss_at_coupler

    def _get_p_photon_loss_of_trgt(self, n_SWAPs_1way: int) -> float:
        cav_dur = self.get_full_trip_dur(n_SWAPs_1way)
        p_loss_at_dr = 1 - np.exp(-cav_dur / self.T1c)
        return p_loss_at_dr

    def _get_residual_pauli_sum(self, n_SWAPs_1way: int) -> float:
        """Table III in SWS paper"""
        residual_paulis_ctrl = self._get_residual_pauli_ctrl(n_SWAPs_1way)
        residual_paulis_trgt = self._get_residual_pauli_trgt(n_SWAPs_1way)
        return residual_paulis_ctrl + residual_paulis_trgt

    def _get_residual_pauli_ctrl(self, n_SWAPs_1way: int) -> float:
        """Table III in SWS paper"""
        t_travel = self.get_full_trip_dur(n_SWAPs_1way) - self.t_SWS
        residual_paulis_ctrl = [0] * 3
        residual_paulis_ctrl[0] = self.residual_paulis_ctrl_nn[0] + 1 - np.exp(-t_travel / (520 * 1000))
        residual_paulis_ctrl[2] = self.residual_paulis_ctrl_nn[2] + 1 - np.exp(-t_travel / (4 * 1000))
        return sum(residual_paulis_ctrl)

    def _get_residual_pauli_trgt(self, n_SWAPs_1way: int) -> float:
        """Table III in SWS paper"""
        t_travel = self.get_full_trip_dur(n_SWAPs_1way) - self.t_SWS
        residual_paulis_trgt = [0] * 3
        residual_paulis_trgt[0] = self.residual_paulis_trgt_nn[0] + 1 - np.exp(-t_travel / (1100 * 1000))
        residual_paulis_trgt[2] = self.residual_paulis_trgt_nn[2] + 1 - np.exp(-t_travel / (4.8 * 1000))
        return sum(residual_paulis_trgt)

    def apply_depol2_err(self, c: stim.Circuit, uid_pair: tuple[int, int], dist: int, dur: int):
        p2 = self.get_p_CNOT_effective(dur)
        if not np.isclose(p2, 0):
            c.append("DEPOLARIZE2", uid_pair, p2)

    @override
    def apply_effective_idle_err(self, c: stim.Circuit, uids: list[int], dur: int):
        # since target qubits are idle during CZ, it is also decoherence error during idling
        p_flag = self._get_p_photon_loss_of_trgt(dur)
        if not np.isclose(p_flag, 0):
            c.append("DEPOLARIZE1", uids, p_flag)

    @override
    def get_p_CNOT_effective(self, n_SWAPs_1way: int) -> float:
        p_loss_ctrl = self._get_p_photon_loss_of_ctrl(n_SWAPs_1way)
        p_loss_trgt = self._get_p_photon_loss_of_trgt(n_SWAPs_1way)
        p_total_pauli = self._get_residual_pauli_sum(n_SWAPs_1way)
        p_total = p_loss_ctrl + p_loss_trgt + p_total_pauli
        return p_total

    @override
    def to_dict(self) -> dict:
        return {
            "p1": self.p1,
            "p_flip_bef_meas": self.p_flip_bef_meas,
            "t_SWS": self.t_SWS,
            "t_SWAP": self.t_SWAP,
            "T1c": self.T1c,
            "T1dr": self.T1dr,
            "T1cpl": self.T1cpl,
        }

    @staticmethod
    def get_SOTA_backend() -> "SWSwoDetv2Backend":
        backend = SWSwoDetv2Backend(
            p1=SOTA_HW.p1,
            p_flip_bef_meas=SOTA_HW.p_flip_bef_meas,
            t_SWS=SOTA_HW.t_SWS,
            t_SWAP=SOTA_HW.t_SWAP,
            T1c=SOTA_HW.T1c,
            T1dr=SOTA_HW.T1c,
            T1cpl=SOTA_HW.T1t,  # cpl is a transmon
        )
        return backend

    @staticmethod
    def get_SOTA_backend_with_replace(replace_dict: dict[str, Any]) -> "SWSwoDetv2Backend":
        backend = SWSwoDetv2Backend.get_SOTA_backend()
        for key, value in replace_dict.items():
            assert hasattr(backend, key), f"Key {key} not found in {backend}"
            setattr(backend, key, value)
        return backend


def get_SWS_backend_with_replace(backend_type: str, a: float, b: float) -> SWSv2Backend | SWSwoDetv2Backend:
    """Use lifetime in milliseconds and SWAP rate in inverse microseconds."""
    models = {"swsv2": SWSv2Backend, "sws_wodetv2": SWSwoDetv2Backend}
    if backend_type not in models or a <= 0 or b <= 0:
        raise ValueError("Expected a Fig. 14 model and positive hardware parameters")
    return models[backend_type].get_SOTA_backend_with_replace(
        {"T1c": 1000 * a, "T1dr": 1000 * a, "t_SWAP": 1 / b}
    )
