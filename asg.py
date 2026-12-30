import numpy as np
from collections import deque
import networkx as nx

class AspectSyntaxGraphBuilder:

    NEGATION_WORDS = {
        'not', "n't", 'no', 'never', 'neither', 'nor', 'none', 'nothing',
        'hardly', 'scarcely', 'barely', 'without', 'nope', 'nowhere',
        'nobody', 'noone', 'nada'
    }

    INTENSIFIER_WORDS = {
        'very', 'really', 'so', 'too', 'extremely', 'absolutely',
        'highly', 'quite', 'rather', 'fairly', 'super',
        'completely', 'totally', 'entirely', 'utterly',
        'tremendously', 'enormously', 'immensely', 'incredibly',
        'exceptionally', 'remarkably', 'surprisingly', 'strikingly',
        'deeply', 'profoundly', 'intensely',
        'definitely', 'certainly', 'indeed',
        'especially', 'particularly', 'notably',
        'most', 'more', 'very'
    }

    BLOCK_DOWN_WORDS = {
        'and', 'or', 'but', 'nor', 'yet',
        'for', 'so',
        'although', 'though', 'even_though',
        'whereas', 'while',
        'because', 'since', 'as', 'if',
        'unless', 'until', 'when', 'after', 'before',
        'however', 'therefore', 'otherwise', 'then'
    }

    PUNCTUATION = {
        '.', ',', '!', '?', ';', ':', '-', '(', ')', '[', ']', '"', "'",
        '...', '\u2013', '\u2014', '\u2018', '\u2019', '\u201c', '\u201d', '{', '}', '...', '..'
    }

    PUNCTUATION_POS = {
        '.', ',', ':', ';', '``', "''", '-LRB-', '-RRB-', '-LSB-', '-RSB-',
        '...', '--', '\u2018', '\u2019', '\u201c', '\u201d'
    }

    BLOCKING_DEPRELS = {
        'cc', 'conj', 'punct', 'appos',
        'discourse', 'parataxis', 'orphan'
    }

    def __init__(self, data: dict, aspect_index: int = 0):
        self.tokens = data["token"]
        self.dep_head = data["dep_head"]
        self.con_head = data["con_head"]
        self.con_mapnode = data["con_mapnode"]
        self.N = len(self.tokens)

        self.pos = data.get("pos", None)
        self.dep_rels = data.get("dep_rels", None)

        if not data.get("aspects") or aspect_index >= len(data["aspects"]):
            raise ValueError(f"invalid aspect_index: {aspect_index}")

        self.aspect = data["aspects"][aspect_index]
        self.from_idx = self.aspect["from"]
        self.to_idx = self.aspect["to"]
        self.con_lca = self.aspect.get("con_lca")
        self.aspect_indices = set(range(self.from_idx, self.to_idx))

        self.all_aspect_indices = set()
        for asp in data["aspects"]:
            self.all_aspect_indices.update(range(asp["from"], asp["to"]))
        self.other_aspect_indices = self.all_aspect_indices - self.aspect_indices

        self.children = {i: [] for i in range(self.N)}
        self.parents = {i: [] for i in range(self.N)}
        for i, head in enumerate(self.dep_head):
            if head != -1 and 0 <= head < self.N:
                self.children[head].append(i)
                self.parents[i].append(head)

    def _is_punctuation(self, idx: int) -> bool:
        if self.tokens[idx] in self.PUNCTUATION:
            return True
        if self.pos and idx < len(self.pos) and self.pos[idx] in self.PUNCTUATION_POS:
            return True
        if self.dep_rels and idx < len(self.dep_rels) and self.dep_rels[idx] == 'punct':
            return True
        return False

    def _is_blocking_relation(self, idx: int) -> bool:
        if self.dep_rels and idx < len(self.dep_rels) and self.dep_rels[idx] in self.BLOCKING_DEPRELS:
            return True
        if self.tokens[idx].lower() in self.BLOCK_DOWN_WORDS:
            return True
        return False

    def _map_con_lca_to_node_index(self):
        if self.con_lca is None:
            return None
        terminal_count = 0
        for i, label in enumerate(self.con_mapnode):
            if label in self.tokens:
                if terminal_count == self.con_lca:
                    return i
                terminal_count += 1
        return self.con_lca

    def _get_constituency_related_tokens(self):
        lca_node = self._map_con_lca_to_node_index()
        if lca_node is None:
            return set()

        n = len(self.con_head)
        subtree_nodes = set()
        stack = [lca_node]
        while stack:
            node = stack.pop()
            subtree_nodes.add(node)
            for child in range(n):
                if self.con_head[child] == node and child not in subtree_nodes:
                    stack.append(child)

        related_tokens = set()
        for node in subtree_nodes:
            is_leaf = not any(self.con_head[c] == node for c in range(n))
            if is_leaf and node < self.N:
                if not self._is_punctuation(node) and node not in self.other_aspect_indices:
                    related_tokens.add(node)
        return related_tokens

    def _get_dependency_related_tokens(self, max_hops: int = 2):
        related = set()
        queue = deque()
        visited = set(self.aspect_indices)

        related.update(self.aspect_indices)

        for idx in self.aspect_indices:
            for parent in self.parents[idx]:
                if parent not in visited:
                    queue.append((parent, 1))
                    visited.add(parent)
            for child in self.children[idx]:
                if child not in visited:
                    queue.append((child, 1))
                    visited.add(child)

        while queue:
            node, hop = queue.popleft()
            if hop > max_hops:
                continue
            if self._is_punctuation(node) or self._is_blocking_relation(node):
                continue
            if node in self.other_aspect_indices:
                for parent in self.parents[node]:
                    if parent not in visited:
                        queue.append((parent, hop + 1))
                        visited.add(parent)
                continue

            related.add(node)

            for parent in self.parents[node]:
                if parent not in visited:
                    queue.append((parent, hop + 1))
                    visited.add(parent)
            for child in self.children[node]:
                if child not in visited:
                    queue.append((child, hop + 1))
                    visited.add(child)

        related.update(self._find_negation_and_intensifiers(related, max_extra_hops=2))
        return related

    def _find_negation_and_intensifiers(self, current_related: set, max_extra_hops: int = 2):
        signal_words = self.NEGATION_WORDS | self.INTENSIFIER_WORDS
        found = set()
        frontier = set(current_related)
        visited = set(frontier)

        for _ in range(max_extra_hops):
            next_frontier = set()
            for node in frontier:
                for neighbor in self.children[node] + self.parents[node]:
                    if neighbor in visited or neighbor < 0 or neighbor >= self.N:
                        continue
                    visited.add(neighbor)
                    next_frontier.add(neighbor)
                    if self.tokens[neighbor].lower() in signal_words:
                        found.add(neighbor)
            frontier = next_frontier
            if not frontier:
                break
        return found

    def _compute_syntax_threshold(self, max_hops: int = 2):
        import numpy as np
        candidates = []

        if self.con_head is not None and len(self.con_head) > self.N:
            for aspect_idx in self.aspect_indices:
                if aspect_idx < len(self.con_head):
                    parent = self.con_head[aspect_idx]
                    if parent >= self.N:
                        leaves = [c for c in range(self.N)
                                  if c < len(self.con_head) and self.con_head[c] == parent]
                        if leaves:
                            span = max(leaves) - min(leaves) + 1
                            candidates.append(float(span))

        dep_lengths = [abs(child - head) for child, head in enumerate(self.dep_head)
                       if head != -1 and 0 <= head < self.N]
        if dep_lengths:
            candidates.append(np.mean(dep_lengths))
            candidates.append(np.percentile(dep_lengths, 75))

        for aspect_idx in self.aspect_indices:
            if not (0 <= aspect_idx < self.N):
                continue
            visited = {aspect_idx}
            queue = [(aspect_idx, 0)]
            max_dist = 0
            while queue:
                node, hops = queue.pop(0)
                max_dist = max(max_dist, abs(node - aspect_idx))
                if hops >= max_hops:
                    continue
                for child, head in enumerate(self.dep_head):
                    if head == node and child not in visited:
                        visited.add(child)
                        queue.append((child, hops + 1))
                    if child == node and head != -1 and 0 <= head < self.N and head not in visited:
                        visited.add(head)
                        queue.append((head, hops + 1))
            if max_dist > 0:
                candidates.append(float(max_dist) * 1.2)

        threshold = float(np.median(candidates)) if candidates else self.N / 3.0

        threshold = max(2.0, min(self.N * 0.76, threshold))
        return threshold


    def build_syntax_graph(self, a, b, max_hops: int = 2, use_constituency: bool = True, use_dependency: bool = True):
        threshold = self._compute_syntax_threshold(max_hops=max_hops)

        related_indices = set()
        for i in range(self.N):
            min_dist = min(abs(i - aspect_idx) for aspect_idx in self.aspect_indices)
            if min_dist < threshold:
                related_indices.add(i)

        related_indices = {i for i in related_indices
                           if not self._is_punctuation(i)
                           and i not in self.other_aspect_indices
                           and 0 <= i < self.N}

        related_indices.update(self.aspect_indices)

        related_array = np.zeros(self.N, dtype=np.int32)
        for idx in related_indices:
            related_array[idx] = 1

        syntax_matrix = np.zeros((self.N, self.N), dtype=np.int32)

        for child, head in enumerate(self.dep_head):
            if head != -1 and 0 <= head < self.N:
                if child in related_indices and head in related_indices:
                    syntax_matrix[child, head] = 1
                    syntax_matrix[head, child] = 1

        if use_constituency and self.con_head is not None:
            n_con = len(self.con_head)
            non_terminals = set(range(self.N, n_con))

            for parent in non_terminals:
                leaves = [c for c in range(self.N) if self.con_head[c] == parent]
                related_leaves = [leaf for leaf in leaves if leaf in related_indices]
                if len(related_leaves) > 1:
                    for i in range(len(related_leaves)):
                        for j in range(i + 1, len(related_leaves)):
                            u, v = related_leaves[i], related_leaves[j]
                            syntax_matrix[u, v] = 1
                            syntax_matrix[v, u] = 1

        for aspect_idx in self.aspect_indices:
            if 0 <= aspect_idx < self.N:
                syntax_matrix[aspect_idx, aspect_idx] = 1

        return related_array, syntax_matrix


    def expand_to_subword(self, related_array, syntax_matrix, word_mapback):
        word_mapback_np = np.array(word_mapback, dtype=np.int64)

        subword_related_array = related_array[word_mapback_np]

        subword_syntax_matrix = syntax_matrix[np.ix_(word_mapback_np, word_mapback_np)]

        return subword_related_array, subword_syntax_matrix

    def build_subword_syntax_graph(self, a, b, word_mapback, max_hops: int = 2,
                                    use_constituency: bool = True, use_dependency: bool = True):
        related_array, syntax_matrix = self.build_syntax_graph(
            a, b,
            max_hops=max_hops,
            use_constituency=use_constituency,
            use_dependency=use_dependency
        )
        return related_array, syntax_matrix

def check_prom_relevance(prom: str, proms: str, tokens: list, related_array: np.ndarray) -> int:
    if not prom:
        return 0
    if prom.strip().upper() == "NONE" and proms.strip() != "neutral":
        return 0

    prom_words = prom.strip().split()

    prom_indices = []
    for word in prom_words:
        indices = [i for i, t in enumerate(tokens) if t.lower() == word.lower()]
        prom_indices.extend(indices)

    if not prom_indices:
        return 1

    for idx in prom_indices:
        if related_array[idx] == 1:
            return 0

    return 1

if __name__ == "__main__":
    data = {
        "token": ["Boot", "time", "is", "super", "fast", ",",
                  "around", "anywhere", "from", "35", "seconds",
                  "to", "1", "minute", "."],
        "pos": ["NN", "NN", "VBZ", "JJ", "RB", ",",
                "RB", "RB", "IN", "CD", "NNS",
                "TO", "CD", "NN", "."],
        "aspects": [{"term": ["Boot", "time"], "from": 0, "to": 2,
                     "polarity": "positive", "con_lca": 0}],
        "dep_head": [1, 3, 3, -1, 3, 3, 7, 3, 7, 10, 8, 8, 13, 11, 3],
        "dep_rels": ["nn", "nsubj", "cop", "root", "advmod", "punct",
                     "advmod", "advmod", "prep", "num", "pobj",
                     "prep", "num", "pobj", "punct"],
        "con_head": [-1, 0, 1, 2, 2, 1, 5, 5, 7, 5, 9, 5, 5,
                     12, 12, 12, 15, 16, 16, 18, 18, 15, 21, 21, 23, 23, 1],
        "con_mapnode": ["TOP[N]", "S[N]", "NP[N]", "Boot", "time", "VP[N]", "is",
                        "ADJP[N]", "super", "ADVP[N]", "fast", ",", "ADVP[N]",
                        "around", "anywhere", "PP[N]", "PP[N]", "from", "NP[N]",
                        "35", "seconds", "PP[N]", "to", "NP[N]", "1", "minute", "."],
    }


    word_mapback = [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7, 7,
        8,
        9,
        10, 10,
        11,
        12,
        13,
        14,
    ]

    subword_tokens = [
        "Boot", "time", "is", "super", "fast", ",",
        "around", "any", "\u0023\u0023where",
        "from", "35", "second", "\u0023\u0023s",
        "to", "1", "minute", "."
    ]

    M = len(word_mapback)
    N = len(data["token"])

    print(f"number of original words N = {N}")
    print(f"number of subwords      M = {M}\n")

    builder = AspectSyntaxGraphBuilder(data, aspect_index=0)

    sub_related, sub_matrix = builder.build_subword_syntax_graph(0, 0, word_mapback, max_hops=2)

    orig_related, orig_matrix = builder.build_syntax_graph(0, 0, max_hops=2)

    print("=" * 70)
    print("[word level]")
    print(f"  Shape: related_array={orig_related.shape}, syntax_matrix={orig_matrix.shape}")
    print("  relevance map:")
    for i, (tok, val) in enumerate(zip(data["token"], orig_related)):
        mark = "yes" if val == 1 else "no"
        print(f"    [{i:2d}] {tok:<12} {mark} ({val})")

    print()
    print("=" * 70)
    print("[BERT subword level]")
    print(f"  Shape: related_array={sub_related.shape}, syntax_matrix={sub_matrix.shape}")
    print("  relevance map:")
    for j, (sub_tok, val) in enumerate(zip(subword_tokens, sub_related)):
        orig_word_idx = word_mapback[j]
        orig_word = data["token"][orig_word_idx]
        mark = "yes" if val == 1 else "no"
        print(f"    [{j:2d}] {sub_tok:<12} {mark} ({val})  <- original word [{orig_word_idx}] {orig_word}")

    print()
    print("=" * 70)
    print("subword level matrix (17x17):")
    np.set_printoptions(linewidth=160, formatter={'int': lambda x: f"{x:2d}"})
    print(sub_matrix)

    related_array, _ = builder.build_syntax_graph(0, 0, max_hops=2)
    print(related_array)

    res1 = check_prom_relevance("NONE","positive", builder.tokens, related_array)
    print(f"prom='NONE' -> result: {res1}")

    res2 = check_prom_relevance("fast","positive", builder.tokens, related_array)
    print(f"prom='fast' -> result: {res2}")

    res3 = check_prom_relevance("minute","positive", builder.tokens, related_array)
    print(f"prom='minute' -> result: {res3}")

    res4 = check_prom_relevance("Boot minute","positive", builder.tokens, related_array)
    print(f"prom='Boot minute' -> result: {res4}")
