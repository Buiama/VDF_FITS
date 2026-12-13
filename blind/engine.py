import secrets

from gmpy2 import mpz

from blind.models import BlindSetup, BlindState, BlindResult
from helpers.executors import get_worker_group
from simple.models import VDFProof
from simple.vdf import SimpleVDF


def _unblind_batch_worker(chunk_items: list[int], extra_args: tuple[dict[int, mpz], dict[int, mpz]]
                          ) -> list[tuple[int, mpz]]:
    checkpoints, round_blinders = extra_args
    group = get_worker_group()

    inv_mod = group.inv
    mul_mod = group.mul

    res = []
    for step in chunk_items:
        c_tilde = checkpoints[step]
        b_k = round_blinders[step]
        res.append((step, mul_mod(c_tilde, inv_mod(b_k))))
    return res


def _compute_unblind_state_batch_worker(chunk_steps: list[int], extra_args: tuple[dict[int, mpz], mpz]
                                        ) -> list[tuple[int, mpz]]:
    setup_blinders, s = extra_args
    group = get_worker_group()

    pow_mod = group.pow

    res = []
    for step in chunk_steps:
        b_k = setup_blinders[step]
        res.append((step, pow_mod(b_k, s)))
    return res


class BlinderEngine:
    def __init__(self, vdf: SimpleVDF):
        self.vdf = vdf

    def create_setup(self, g: mpz, T: int, delta: int) -> BlindSetup:
        sol = self.vdf.solve(g, T, delta)
        return BlindSetup(g=g, h=sol.y, T=T, blinders=sol.checkpoints)

    def compute_r(self, setup: BlindSetup, s: mpz) -> mpz:
        return self.vdf.group.pow(setup.g, s)

    def blind(self, setup: BlindSetup, x: mpz) -> tuple[mpz, mpz, mpz]:
        s_bits = self.vdf.group.N.bit_length() + self.vdf.challenge_bits

        s = mpz(secrets.randbits(s_bits))
        r = self.compute_r(setup, s)
        x_tilde = self.blind_input(x, r)
        return x_tilde, r, s

    def compute_unblind_state(self, setup: BlindSetup, s: mpz, r: mpz) -> BlindState:
        pow_mod = self.vdf.group.pow
        r_T = pow_mod(setup.h, s)

        steps = list(setup.blinders.keys())

        def _prepare_chunk(chunk: list[int], args: tuple[dict[int, mpz], mpz]) -> tuple[dict[int, mpz], mpz]:
            blinders, s_val = args
            return {step: blinders[step] for step in chunk}, s_val

        extra_args = (setup.blinders, s)
        batch_results = self.vdf.executor.run_batch(steps, _compute_unblind_state_batch_worker,
                                                    extra_args, _prepare_chunk)
        blinders = dict(batch_results)

        return BlindState(r=r, r_T=r_T, T=setup.T, blinders=blinders)

    def blind_input(self, x: mpz, r: mpz) -> mpz:
        return self.vdf.group.mul(x, r)

    def unblind_output(self, y_tilde: mpz, r_T: mpz) -> mpz:
        inv_r_T = self.vdf.group.inv(r_T)
        return self.vdf.group.mul(y_tilde, inv_r_T)

    def unblind_checkpoints(self, checkpoints: dict[int, mpz], round_blinders: dict[int, mpz]) -> dict[int, mpz]:
        steps = list(checkpoints.keys())

        def _prepare_chunk(chunk: list[int], args: tuple[dict[int, mpz], dict[int, mpz]]
                           ) -> tuple[dict[int, mpz], dict[int, mpz]]:
            cp, r_blinders = args
            return {step: cp[step] for step in chunk}, {step: r_blinders[step] for step in chunk}

        extra_args = (checkpoints, round_blinders)
        batch_results = self.vdf.executor.run_batch(steps, _unblind_batch_worker, extra_args, _prepare_chunk)
        return dict(batch_results)

    def eval_single_step(self, setup: BlindSetup, x: mpz, delta: int) -> BlindResult:
        x_tilde, _, s = self.blind(setup, x)
        y_tilde = self.vdf.evaluate_squarings(x_tilde, 1)
        b_1 = self.vdf.get_intermediate_value(setup.blinders, 1, delta)
        r_term = self.vdf.group.pow(b_1, s)
        y = self.unblind_output(y_tilde, r_term)
        return BlindResult(y=y, proof=VDFProof(mu_values=[]))
