"""并查集（Union-Find）—— 传递闭包用。

PPT 第 11 页："If A≈B and B≈C, all three are duplicates. Keep one per
connected component." 并把候选对*直接*丢进 Union-Find，不做二次复核。

关键实现点：
* 路径压缩 + 按秩合并 -> 摊还 O(α(n))，几乎是常数
* ``components()`` 要稳定输出：按最小元素排序，保证同样的输入得到同样的输出，
  否则"保留哪一条"会随机漂移，实验不可复现
"""

from __future__ import annotations

from typing import Hashable, Iterable


class UnionFind:
    def __init__(self, items: Iterable[Hashable] = ()):
        self.parent: dict[Hashable, Hashable] = {}
        self.size: dict[Hashable, int] = {}
        for it in items:
            self.add(it)
        self._n_union = 0

    def add(self, x: Hashable) -> None:
        if x not in self.parent:
            self.parent[x] = x
            self.size[x] = 1

    def find(self, x: Hashable) -> Hashable:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # 路径压缩
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: Hashable, b: Hashable) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self._n_union += 1
        return True

    def connected(self, a: Hashable, b: Hashable) -> bool:
        return self.find(a) == self.find(b)

    def components(self) -> list[list[Hashable]]:
        groups: dict[Hashable, list[Hashable]] = {}
        for x in self.parent:
            groups.setdefault(self.find(x), []).append(x)
        out = [sorted(v, key=str) for v in groups.values()]
        out.sort(key=lambda g: str(g[0]))
        return out

    @property
    def n_components(self) -> int:
        return len({self.find(x) for x in self.parent})

    @property
    def n_merges(self) -> int:
        return self._n_union

    def __len__(self) -> int:
        return len(self.parent)
