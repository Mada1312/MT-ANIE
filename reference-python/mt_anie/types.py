from dataclasses import dataclass, field
import re
import time

MAX_CHATS = 1024
MAX_TEXT = 16384
MAX_HOPS = 8
TERMS = re.compile(r"[^\W_]+(?:_[^\W_]+)*|[^\s\w]", re.UNICODE)


def ident(value: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or "\0" in value:
        raise ValueError("expected nonempty identifier of at most 128 characters")
    return value


@dataclass(frozen=True)
class Access:
    """A trusted adapter must construct this from authenticated authorization."""
    tenant: str
    read: tuple[str, ...]
    write: tuple[str, ...] = ()

    def __post_init__(self):
        ident(self.tenant)
        for group in (self.read, self.write):
            if type(group) is not tuple or len(group) > MAX_CHATS:
                raise ValueError("invalid grant list")
            for chat in group:
                ident(chat)


@dataclass(frozen=True)
class Evidence:
    id: str
    chat: str
    body: str
    key: str = ""
    effective: int = 0
    links: tuple[str, ...] = ()

    def __post_init__(self):
        ident(self.id)
        ident(self.chat)
        if self.key:
            ident(self.key)
        if not isinstance(self.body, str) or not 0 < len(self.body) <= MAX_TEXT:
            raise ValueError("invalid evidence size")
        if type(self.effective) is not int or not -2**63 <= self.effective < 2**63:
            raise ValueError("invalid effective timestamp")
        if type(self.links) is not tuple or len(self.links) > 8:
            raise ValueError("invalid dependency list")
        for key in self.links:
            ident(key)


@dataclass(frozen=True)
class SearchPolicy:
    mode: str = "graph"
    budget: int = 320
    seeds: int = 12
    hops: int = 2

    def __post_init__(self):
        if self.mode not in {"recent", "bm25", "temporal", "graph"}:
            raise ValueError("invalid policy")
        for value, lo, hi in ((self.budget, 1, 1_000_000), (self.seeds, 1, 64),
                              (self.hops, 0, MAX_HOPS)):
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError("invalid resource policy")


@dataclass(frozen=True)
class Query:
    text: str
    at: int = field(default_factory=lambda: int(time.time()))
    known: int = 2**63-1
    required: tuple[str, ...] = ()
    policy: SearchPolicy = field(default_factory=SearchPolicy)

    def __post_init__(self):
        if not isinstance(self.text, str) or len(self.text) > 4096:
            raise ValueError("invalid query")
        for number in (self.at, self.known):
            if type(number) is not int or not -2**63 <= number < 2**63:
                raise ValueError("invalid snapshot")
        if type(self.required) is not tuple or len(self.required) > 32:
            raise ValueError("invalid required-key list")
        for key in self.required:
            ident(key)


@dataclass(frozen=True)
class Record:
    seq: int
    evidence: Evidence

    @property
    def cost(self):
        return len(TERMS.findall(self.evidence.body)) + 1


@dataclass(frozen=True)
class Result:
    records: tuple[Record, ...]
    state: str
    units: int

    @property
    def ids(self):
        return tuple(record.evidence.id for record in self.records)
