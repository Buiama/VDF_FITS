"""Private-chain (withholding / long-range style) attack on R3V, as a race model.

The leader schedule is public and deterministic: the candidates of height h are the identities at queue
positions ((h - 1) * n_w + j) mod N, j = 0..n_w-1 (identities are numbered in queue order). The adversary
controls a set A, forks from the public chain at height h0 = start - 1 and builds a private branch, never
publishing on the public one. A private block at height h needs an adversarial candidate of height h: with
none, the private branch is stuck for good, because honest blocks are valid only on their own parent (their
VRF input differs). Public blocks need an honest candidate: with none the public chain halts.

Times (in units of one puzzle step, tau = 1): the first of the m candidates of a height finishes after
min of m geometric(1/D) variables. A public height costs `delay` more (the next round starts when the block has
arrived), the adversary hears about public blocks at once and needs no network for its own. The attack
succeeds at the first moment when the private branch is strictly longer than the public one and at least k
public blocks lie after the fork, i.e. publishing then reverts k blocks. Honest forks are ignored (second order).

Validated pieces: per-height timing = the DoS experiments (disabled candidates = adversarial ones), the structural
rules = tests/test_private_attack.py against the real protocol.
"""
import math
import random
from math import comb, exp, factorial, gcd


def window(height: int, n: int, n_w: int) -> list[int]:
    """Candidates (identity numbers) of `height`."""
    if n_w >= n:
        return list(range(n))
    return [((height - 1) * n_w + j) % n for j in range(n_w)]


def geometric(rng: random.Random, difficulty: int) -> int:
    if difficulty == 1:
        return 1
    return max(1, math.ceil(math.log(1.0 - rng.random()) / math.log1p(-1.0 / difficulty)))


def race_succeeds(n: int, n_w: int, adversary: set[int], difficulty: int, delay: float, k: int, start: int,
                  horizon: int, rng: random.Random) -> bool:
    """One trial: can the adversary revert at least k public blocks, forking at height start - 1?"""
    h0 = start - 1
    public_height = private_height = h0
    public_time = private_time = 0.0

    def next_public(height: int, now: float) -> float:
        honest = [c for c in window(height, n, n_w) if c not in adversary]
        if not honest:
            return math.inf
        return now + delay + min(geometric(rng, difficulty) for _ in honest)

    def next_private(height: int, now: float) -> float:
        mine = [c for c in window(height, n, n_w) if c in adversary]
        if not mine:
            return math.inf
        return now + min(geometric(rng, difficulty) for _ in mine)

    t_public = next_public(public_height + 1, public_time)
    t_private = next_private(private_height + 1, private_time)
    while True:
        if t_public == math.inf and t_private == math.inf:
            return False
        if public_height - h0 >= horizon:
            return False
        if t_public <= t_private:            # при равенстве сначала публичный: консервативно для адверсария
            public_height += 1
            public_time = t_public
            t_public = next_public(public_height + 1, public_time)
        else:
            private_height += 1
            private_time = t_private
            if private_height - h0 >= horizon + k:
                return False
            t_private = next_private(private_height + 1, private_time)
        if private_height > public_height and public_height - h0 >= k:
            return True


def success_probability(n: int, n_w: int, adversary: set[int], difficulty: int, delay: float, k: int, start: int,
                        trials: int, rng: random.Random, horizon: int = 30) -> float:
    return sum(race_succeeds(n, n_w, adversary, difficulty, delay, k, start, horizon, rng) for _ in range(trials)) / trials


# ---------------------------------------------------------------- placements

def random_placement(n: int, count: int, rng: random.Random) -> set[int]:
    return set(rng.sample(range(n), count))


def dense_placement(n_w: int, windows: int, start: int = 1) -> set[int]:
    """Idealised control of positions: n_w - 1 of the n_w places in each of `windows` consecutive windows.
    Needs honest identities interleaved at exactly one place per window, so this is an upper bound for the adversary."""
    first = (start - 1) * n_w
    return {first + w * n_w + j for w in range(windows) for j in range(n_w - 1)}


# ---------------------------------------------------------------- start of the attack

def start_policies(n: int, n_w: int, adversary: set[int], difficulty: int, delay: float, k: int, rng: random.Random,
                   select_trials: int = 50, eval_trials: int = 300) -> tuple[float, float]:
    """(random start, best start): the adversary knows the schedule but not the future puzzle times. The random-start
    probability is the mean over all starts of the schedule period. The best start is chosen with one batch of trials
    and evaluated with an independent one (otherwise the maximum of noisy estimates would be biased upwards)."""
    period = n // gcd(n, n_w)
    estimates = [success_probability(n, n_w, adversary, difficulty, delay, k, s, select_trials, rng)
                 for s in range(1, period + 1)]
    best = 1 + max(range(period), key=lambda i: estimates[i])
    best_p = success_probability(n, n_w, adversary, difficulty, delay, k, best, eval_trials, rng)
    random_p = sum(estimates) / period          # среднее по всем стартам периода = вероятность при случайном старте
    return random_p, best_p


# ---------------------------------------------------------------- reference: Bitcoin

def nakamoto_success(q: float, z: int) -> float:
    """Probability that an attacker with hash-power share q ever catches up from z blocks behind
    (Nakamoto 2008, Section 11)."""
    p = 1.0 - q
    if q >= p:
        return 1.0
    lam = z * q / p
    total = 1.0
    for j in range(z + 1):
        total -= exp(-lam) * lam ** j / factorial(j) * (1.0 - (q / p) ** (z - j))
    return total
