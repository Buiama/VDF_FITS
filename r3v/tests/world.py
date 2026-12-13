"""Shared fixtures for the consensus tests: a small world of identities, keys and a protocol."""
import dataclasses
import random
from dataclasses import dataclass

from r3v.block import Block, sign_block
from r3v.identity import IdentityRegistry, MockAttestationService, create_genesis
from r3v.params import PuzzleParams
from r3v.rsa_fdh import PrivateKey, PublicKey, generate_keypair
from r3v.state import ChainState, Protocol, ProtocolParams
from r3v.testing import make_test_group


@dataclass
class World:
    protocol: Protocol
    ias: MockAttestationService
    keys: list[PrivateKey]          # keys[i] <-> platform-i; the first `genesis_size` are genesis members
    registry: IdentityRegistry
    genesis: ChainState

    def sk_of(self, pk: PublicKey) -> PrivateKey:
        for key in self.keys:
            if key.public == pk:
                return key
        raise KeyError("unknown public key")

    @property
    def group(self):
        return self.protocol.group


def make_world(genesis_size: int = 6, spare_keys: int = 4, n_w: int = 2, difficulty: int = 8, delta: int = 4,
               window: int = 64, seed: int = 300) -> World:
    rng = random.Random(seed)
    keys = [generate_keypair(512, rng) for _ in range(genesis_size + spare_keys)]
    ias = MockAttestationService(generate_keypair(512, rng))
    registry = create_genesis(ias, [(f"platform-{i}".encode(), keys[i].public) for i in range(genesis_size)])
    params = ProtocolParams(puzzle=PuzzleParams(group=make_test_group(), difficulty=difficulty, delta=delta),
                            n_w=n_w, enrollment_window=window)
    protocol = Protocol(params)
    return World(protocol, ias, keys, registry, protocol.genesis_state(registry))


def race(world: World, state: ChainState, **block_kwargs) -> Block:
    """All candidates search; the one needing the fewest steps wins (equal speeds)."""
    blocks = [world.protocol.produce_block(world.sk_of(pk), state, **block_kwargs)
              for pk in world.protocol.candidates(state)]
    return min(blocks, key=lambda b: b.t)


def forge(world: World, block: Block, signer: PrivateKey, **changes) -> Block:
    """Change fields, then re-sign and re-seal so that only the intended check can fail."""
    return sign_block(dataclasses.replace(block, **changes), signer, world.group)
