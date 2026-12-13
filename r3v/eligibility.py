"""Age queue: the 'robust round robin' leader-candidate selection of R3V (Eligible predicate).

The paper defines the age of an identity as the number of rounds since its latest message (enrolment or
block) appeared in the ledger, sorts identities by decreasing age, takes the N_w oldest as leader candidates
and resets their age to zero (they move to the end of the queue, Fig. 2).

Implementation choice: instead of re-scanning the ledger down to depth N_v on every call, each chain state
stores the queue itself. Because advancing the queue is a deterministic function of the previous queue and
the enrolments in the block, this is equivalent to scanning back to genesis, and N_v is not needed.
Ties (same age) are resolved by queue order, i.e. by enrolment order.
"""
from typing import Iterable

from r3v.identity import Identity
from r3v.rsa_fdh import PublicKey

Queue = tuple[PublicKey, ...]


def initial_queue(members: Iterable[Identity]) -> Queue:
    """Oldest first; at genesis all members have the same age, so enrolment order decides."""
    return tuple(member.pk for member in members)


def candidates(queue: Queue, n_w: int) -> Queue:
    """The N_w oldest identities."""
    return queue[:n_w]


def advance(queue: Queue, n_w: int, new_members: Iterable[PublicKey] = ()) -> Queue:
    """Queue after one round: the candidates (whether or not they won) go to the end keeping their relative
    order, then identities enrolled in that round's block are appended."""
    k = min(n_w, len(queue))
    return queue[k:] + queue[:k] + tuple(new_members)
