"""parse_data.py - generate the syntactic annotation used by LSGAT with Stanza.

What the script does
    Every element of an input split is one review sentence:

        {"token": ["the", "food", "was", "great", "."],
         "aspects": [{"term": ["food"], "from": 1, "to": 2, "polarity": "positive"}]}

    Stanza parses the token list of that sentence and the following fields are
    added to the element:

        pos          PTB / XPOS tag of every token
        dep_head     dependency head of every token, shifted from 1-based to
                     0-based, the root is -1
        dep_rels     dependency label of every token
        con_head     head of every node of the constituency tree
        con_mapnode  label of every node of the constituency tree; a terminal
                     node is the token itself, a non-terminal node carries the
                     special token suffix, for example 'S[N]'
        aa_choice    one entry per pair of aspects, holding the constituent span
                     between the two aspects and the pair of polarities

    Every aspect additionally receives 'con_lca', the lowest common ancestor of
    the aspect span in the constituency tree. Nothing else of the input changes:
    the tokens, the aspects and their gold polarity are kept exactly as they
    are, and no input field is renamed or dropped.

Parser choice (LSGAT uses Stanza)
    Stanza is the neural NLP toolkit released by the Stanford NLP group:
      * constituency parsing: self-attentive neural CRF with character language
        model features (model package ptb3-revised_charlm)
      * dependency parsing: UD-English deep biaffine parser (model package
        combined_charlm)
    This script re-parses the same sentences with it and writes the fields listed
    above, including a recomputation of con_lca and aa_choice.
    The generator of the comparison data, which uses SuPar (biaffine-dep-en and
    crf-con-en), is parse_tree.py. The SuPar rows of the parser comparison table
    and the existing ablation, case study and label analysis results were
    produced with SuPar data.

Dependencies (install them on the machine first)
    pip install stanza tqdm
    python -c "import stanza; stanza.download('en')"

    The download command fetches the English models, roughly 0.5 to 1 GB. The
    pipelines are built with download_method=None, so nothing is downloaded
    during a run: the models have to be present beforehand. The lemma processor
    is listed explicitly for both pipelines because depparse requires tokenize,
    pos and lemma, and a missing lemma model makes Stanza raise
    PipelineRequirementsException.

Usage
    python parse_data.py --data-dir data
    python parse_data.py --data-dir data --datasets MAMS_corenlp1f1 --splits train
    python parse_data.py --data-dir data --out-dir parsed --verify
    python parse_data.py --data-dir data --datasets Tweets_corenlp1f1 --limit 20 --out-dir check

Output
    <out-dir>/<dataset>/<split>.json, or <data-dir>/<dataset>/<split>.json when
    --out-dir is empty, which rewrites the datasets in place. A limited run
    (--limit) is written to <split>_limit<N>.json so that a quick check can never
    overwrite a complete file. The two vocabulary files of a dataset are copied
    into the output directory when that directory is not the input directory,
    so the result is directly usable for training.

Implementation notes (important)
    The reference data, produced with SuPar, stores a preorder list with one
    production per node: an internal node has a non-string lhs() (the label) and
    an rhs() of length equal to the number of children, while a terminal node has
    a plain string lhs() (the word) and an empty rhs(). The files therefore hold

        con_mapnode = ['ROOT[N]', 'S[N]', 'NP[N]', 'the', 'food', ...]
        con_head    = [   -1,       0,      1,       2,      2,   ...]

    This script converts a Stanza constituency tree into exactly that
    representation. Two points matter:
      1) the terminal text is always taken from the tokens of the dataset, from
         left to right, so that mapback[i] <-> token[i] always holds, where
         mapback lists the indices of the words inside con_mapnode; the PTB
         escaping that Stanza applies to some tokens (an opening parenthesis
         becomes -LRB-, for example) therefore never reaches the data;
      2) if the top label of the Stanza tree is not ROOT or TOP, one ROOT layer
         is added so that node0 is ROOT and node1 is the sentence node S, the
         same layout as the main experimental data (TOP then S). dataloader.py
         uses con_mapnode[1] == 'S[N]' to split the output into sentences.

    The pos field is written from the XPOS tags returned by Stanza; the rest of
    the input is left untouched, including fields that the input already carries.

    About the word terminal: the reference representation writes "_ -> word" (the
    lhs is '_' and the word sits in the rhs) and this script copies that form.
    Writing "word -> ()" instead breaks on sentences whose word is literally '_'
    (they exist in MAMS and Tweets, for example "standard _ and _ less common"):
    such a node enters the '_' branch of GetTree_heads and raises IndexError
    because its rhs is empty.

    Interrupted runs: the script writes <out>/<split>.json.partial every
    --checkpoint-every sentences while parsing, and rerunning the same command
    continues from that checkpoint. The final file is written only when the whole
    split is done, because the training scripts use its presence to decide that
    the dataset is finished.

    Pre-flight check (run it before a full pass to confirm the conversion): the
    function self_test() below parses the first few sentences of a split, prints
    the Stanza tree, the rebuilt tree and the label sequence, and writes no file.
    It is not exposed on the command line; call it from Python with the two
    pipelines, for example self_test(nlp_dep, nlp_con, 'data/MAMS_corenlp1f1').

    Data verification: the --verify flag repeats the checks of verify_file() on
    every file that the run produced.
"""
import argparse
import itertools
import json
import os
import shutil

SPECIAL_TOKEN = '[N]'

DEFAULT_DATASETS = ['Restaurants_corenlp1f1', 'laptop1f1', 'MAMS_corenlp1f1', 'Tweets_corenlp1f1']

DEFAULT_SPLITS = ['train', 'valid', 'test']


def patch_torch_load():
    """Stanza model files are old pickles, but recent PyTorch versions (2.6 and
    later) call torch.load(weights_only=True) by default and fail with
    _pickle.UnpicklingError: Weights only load failed ... Unsupported operand 71.
    This forces weights_only=False for the whole process. The models are the
    official Stanford release and are trusted; if that is not acceptable, the
    environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 has the same
    effect."""
    try:
        import torch
        _orig_load = torch.load

        def _patched_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return _orig_load(*args, **kwargs)

        torch.load = _patched_load
        print('[patch] torch.load forced to weights_only=False (old stanza model files)')
    except Exception as e:
        print('[patch][warn] could not patch torch.load: %s' % e)


def GetTree_heads(t):
    heads = [0] * len(t)
    mapnode = [0] * len(t)

    def Findheads(cidx, t, headidx):
        if cidx >= len(t):
            return cidx
        mapnode[cidx] = t[cidx].lhs()
        heads[cidx] = headidx
        if t[cidx].lhs().__str__() == '_':
            mapnode[cidx] = t[cidx].rhs()[0]
            return cidx + 1
        nidx = cidx + 1
        for r in t[cidx].rhs():
            nidx = Findheads(nidx, t, cidx)
        return nidx

    Findheads(0, t, -1)
    return heads, mapnode


def get_path_and_children_dict(heads):
    path_dict, remain_nodes, delete_nodes = {}, list(range(len(heads))), []
    while len(remain_nodes) > 0:
        for idx in remain_nodes:
            if idx not in path_dict:
                path_dict[idx] = [heads[idx]]
                if heads[idx] == -1:
                    delete_nodes.append(idx)
            else:
                last_node = path_dict[idx][-1]
                if last_node not in remain_nodes:
                    path_dict[idx].extend(path_dict[last_node])
                    delete_nodes.append(idx)
                else:
                    path_dict[idx].append(heads[last_node])
        for del_node in delete_nodes:
            remain_nodes.remove(del_node)
        delete_nodes = []
    children_dict = {}
    for x, l in path_dict.items():
        if l[0] == -1:
            continue
        children_dict.setdefault(l[0], []).append(x)
    return path_dict, children_dict


def find_inner_LCA(path_dict, aspect_range):
    path_range = [[x] + path_dict[x] for x in aspect_range]
    path_range.sort(key=lambda l: len(l))
    LCA_node = path_range[0][0]
    for idx in range(len(path_range[0])):
        flag = True
        for pid in range(1, len(path_range)):
            if path_range[0][idx] not in path_range[pid]:
                flag = False
                break
        if flag:
            LCA_node = path_range[0][idx]
            break
    return LCA_node


def find_LCA_and_PATH(A, B):
    for idx in range(min(len(A), len(B))):
        if A[idx] in B:
            return A[idx], A[:idx], B[:B.index(A[idx])]
        elif B[idx] in A:
            return B[idx], A[:A.index(B[idx])], B[:idx]
    return -1, A[:-1], B[:-1]


def FindS(l, children, mapback):
    def inner_Find(x, index):
        if x[index] not in children:
            return x[index]
        return inner_Find(children[x[index]], index)
    return mapback.index(inner_Find(l, 0)), mapback.index(inner_Find(l, -1))


def get_word_range(lca_A, lca_B, path_dict, children, mapback, default_range):
    LCA, pathA, pathB = find_LCA_and_PATH([lca_A] + path_dict[lca_A], [lca_B] + path_dict[lca_B])
    inner_node_LCA = children[LCA][children[LCA].index(pathA[-1]) + 1:children[LCA].index(pathB[-1])] \
        if (len(pathA) and len(pathB)) else []
    word_range = FindS(inner_node_LCA, children, mapback) if len(inner_node_LCA) > 0 else default_range
    return word_range


class _Node(object):
    """Non-terminal label. Deliberately not a str: downstream code tells words and
    constituents apart with
        [x if isinstance(x, str) else str(x) + '[N]' for x in mapnode]
    so a constituent label has to be something other than a str."""
    __slots__ = ('_name',)

    def __init__(self, name):
        self._name = str(name)

    def __str__(self):
        return self._name

    def __repr__(self):
        return self._name


class _Production(object):
    """Mimics a nltk / SuPar Production (provides lhs() and rhs())."""
    __slots__ = ('_lhs', '_rhs')

    def __init__(self, lhs, rhs):
        self._lhs = lhs
        self._rhs = tuple(rhs)

    def lhs(self):
        return self._lhs

    def rhs(self):
        return self._rhs

    def __repr__(self):
        return '%s -> %s' % (self._lhs, ' '.join(str(x) for x in self._rhs))


class _Wrap(object):
    """Puts one ROOT layer around a Stanza tree, keeping node0 = ROOT and
    node1 = the sentence node."""
    def __init__(self, label, children):
        self.label = label
        self.children = children


def _child_list(node):
    if isinstance(node, str):
        return []
    children = getattr(node, 'children', None)
    if children is None:
        try:
            children = list(node)
        except TypeError:
            children = []
    return list(children)


def _label_of(node):
    if isinstance(node, str):
        return node
    label = getattr(node, 'label', None)
    if label is None:
        text = str(node)
        label = text[1:].split()[0] if text.startswith('(') else text
    return str(label)


def tree_to_productions(root, tokens):
    """Convert a Stanza constituency Tree into a SuPar style production list in
    preorder.

    The convention, identical to spans.py and dataloader.py:
      * every node is visited in preorder, one production per node, a parent
        always comes before its children;
      * an internal node has an _Node label as lhs() and an rhs() whose length
        equals its number of children;
      * a terminal node has the form "_ -> word" (the lhs is '_' and the word
        sits in the rhs), the way SuPar writes it; GetTree_heads has a dedicated
        branch for it and takes rhs()[0] as mapnode. This form has to be kept:
        with "word -> ()" a token that is literally '_' enters the '_' branch and
        crashes because its rhs is empty, which happens in MAMS and Tweets;
      * the terminal text always comes from our own tokens, left to right, so
        mapback[i] <-> token[i] always holds and the PTB escaping that Stanza
        applies to brackets and similar tokens never reaches the data.

    Returns (prods, leaf_texts, ok), where ok is False when the number of
    terminals differs from the number of tokens.
    """
    counter = [0]
    leaf_texts = []

    def build(node):
        children = _child_list(node)
        if not children:
            idx = counter[0]
            counter[0] = idx + 1
            text = tokens[idx] if idx < len(tokens) else _label_of(node)
            leaf_texts.append((text, _label_of(node)))
            return ('L', text)
        return ('N', _label_of(node), [build(c) for c in children])

    nested = build(root)
    ok = (counter[0] == len(tokens))

    prods = []

    def emit(item):
        if item[0] == 'L':
            prods.append(_Production(_Node('_'), (item[1],)))
            return
        children = item[2]
        prods.append(_Production(
            _Node(item[1]),
            [_Node(c[1]) if c[0] == 'N' else c[1] for c in children]))
        for c in children:
            emit(c)

    emit(nested)
    return prods, leaf_texts, ok


def check_production_order(con_head):
    """Check that the production list is a legal preorder: the root is 0, every
    parent precedes its children and every subtree is contiguous.

    get_word_range relies on the children being stored in left to right order,
    because it takes the siblings between two children by index, so this property
    has to hold strictly; otherwise the data is silently wrong."""
    n = len(con_head)
    if n == 0 or con_head[0] != -1:
        return False
    if any(h == -1 for h in con_head[1:]):
        return False
    kids = {}
    for i, h in enumerate(con_head):
        if h == -1:
            continue
        if h >= i:
            return False
        kids.setdefault(h, []).append(i)

    def walk(i):
        nxt = i + 1
        for k in kids.get(i, []):
            if k != nxt:
                return -1
            nxt = walk(k)
            if nxt < 0:
                return -1
        return nxt

    return walk(0) == n


def flat_constitution(tokens, special_token=SPECIAL_TOKEN):
    """Fallback constituency tree: ROOT then S then the tokens, a legal format
    with the token order preserved."""
    con_mapnode = ['ROOT' + special_token, 'S' + special_token] + list(tokens)
    con_head = [-1, 0] + [1] * len(tokens)
    return con_head, con_mapnode


def flat_dependencies(n):
    """Fallback dependency tree: the linear chain root <- w1 <- w2 ..."""
    return [-1] + list(range(n - 1)), ['root'] + ['dep'] * (n - 1)


def rebuild_tree(con_head, con_mapnode, special_token=SPECIAL_TOKEN):
    """Rebuild the bracketed string from con_head and con_mapnode, used by the
    self test to compare the converted tree with the Stanza tree."""
    kids = {}
    for i, h in enumerate(con_head):
        if h != -1:
            kids.setdefault(h, []).append(i)

    def rec(i):
        if i not in kids:
            return con_mapnode[i]
        label = con_mapnode[i]
        if label[-len(special_token):] == special_token:
            label = label[:-len(special_token)]
        return '(%s %s)' % (label, ' '.join(rec(k) for k in kids[i]))

    return rec(0)


def _save_json(path, obj):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)


def process_file(file_name, out_name, nlp_dep, nlp_con, special_token=SPECIAL_TOKEN,
                 checkpoint_every=50, resume=False, limit=0):
    """Parse one split file.

    Every checkpoint_every sentences the part that is done is written to
    <out_name>.partial, and rerunning the same command continues from that
    checkpoint when it still matches the input: a few thousand sentences need
    more than ten minutes, so one exception must not throw the work away. The
    final result is written to out_name only, because the training scripts use
    the presence of that file to decide that the split is finished.

    resume skips the sentences that already carry a pos field, so a dataset that
    is partly annotated can be completed without parsing it again. A positive
    limit restricts the whole pass to the first limit sentences of the file.
    """
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(items, **kwargs):
            return items
    sub_len = len(special_token)
    stat = dict(sent=0, skipped=0, resumed=0, dep_fallback=0, con_fallback=0,
                leaf_mismatch=0, struct_bad=0, con_none=0, aa_dropped=0)

    with open(file_name, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if limit > 0 and len(data) > limit:
        data = data[:limit]
        print('[limit] only the first %d sentences of %s are processed' % (limit, file_name))

    ckpt = out_name + '.partial'
    start = 0
    if os.path.exists(ckpt):
        try:
            with open(ckpt, 'r', encoding='utf-8') as f:
                partial = json.load(f)

            def norm(toks):
                return [t.replace('\xa0', '') for t in toks]

            step = max(1, len(partial) // 20)
            same = (isinstance(partial, list) and 0 < len(partial) <= len(data)
                    and all(norm(partial[k]['token']) == norm(data[k]['token'])
                            for k in range(0, len(partial), step)))
            if same:
                start = len(partial)
                stat['resumed'] = start
                data = partial + data[start:]
                print('[resume] continuing from the checkpoint, %d/%d sentences are done'
                      % (start, len(data)))
            else:
                print('[resume] the checkpoint does not match the input, starting from the first sentence')
        except Exception as e:
            print('[resume] the checkpoint is unusable (%s), starting from the first sentence' % e)

    for i in tqdm(range(start, len(data))):
        d = data[i]
        if resume and 'pos' in d:
            stat['skipped'] += 1
            continue
        stat['sent'] += 1
        token = [tok.replace('\xa0', '') for tok in d['token']]
        d['token'] = token
        n_tok = len(token)

        words = []
        try:
            doc = nlp_dep([token])
            if len(doc.sentences) > 0:
                words = doc.sentences[0].words
        except Exception as e:
            print('[warn] dependency parsing failed: %s | %s' % (e, ' '.join(token)[:60]))
        if len(words) != n_tok:
            stat['dep_fallback'] += 1
            print('[warn] the dependency parser returned %d tokens instead of %d, '
                  'falling back to the linear chain: %s'
                  % (len(words), n_tok, ' '.join(token)[:60]))
            dep_head, dep_rels = flat_dependencies(n_tok)
        else:
            dep_head = [w.head - 1 for w in words]
            dep_rels = [w.deprel for w in words]
            d['pos'] = [w.xpos for w in words]
        d['dep_head'] = dep_head
        d['dep_rels'] = dep_rels

        tree = None
        try:
            doc_c = nlp_con([token])
            if len(doc_c.sentences) > 0:
                tree = doc_c.sentences[0].constituency
        except Exception as e:
            print('[warn] constituency parsing failed: %s | %s' % (e, ' '.join(token)[:60]))

        use_flat = False
        if tree is None:
            stat['con_none'] += 1
            use_flat = True
        else:
            root = tree if _label_of(tree) in ('ROOT', 'TOP') else _Wrap('ROOT', [tree])
            prods, leaf_texts, leaf_ok = tree_to_productions(root, token)
            if not leaf_ok:
                stat['leaf_mismatch'] += 1
                print('[warn] the tree has %d terminals instead of %d tokens, '
                      'falling back to the flat tree: %s'
                      % (len(leaf_texts), n_tok, ' '.join(token)[:60]))
                use_flat = True
            else:
                con_head, con_mapnode = GetTree_heads(prods)
                if not check_production_order(con_head):
                    stat['struct_bad'] += 1
                    print('[warn] the production preorder check failed, '
                          'falling back to the flat tree: %s' % ' '.join(token)[:60])
                    use_flat = True
                else:
                    con_mapnode = [x if isinstance(x, str) else x.__str__() + special_token
                                   for x in con_mapnode]
                    if len([w for w in con_mapnode if w[-sub_len:] != special_token]) != n_tok:
                        stat['struct_bad'] += 1
                        use_flat = True
        if use_flat:
            stat['con_fallback'] += 1
            con_head, con_mapnode = flat_constitution(token, special_token)
        d['con_head'] = con_head
        d['con_mapnode'] = con_mapnode

        d['aspects'].sort(key=lambda x: (x['to'], x['from']))

        con_path_dict, con_children = get_path_and_children_dict(con_head)
        mapback = [idx for idx, word in enumerate(con_mapnode) if word[-sub_len:] != special_token]

        for aspect_info in d['aspects']:
            aspect_range = list(range(mapback[aspect_info['from']], mapback[aspect_info['to'] - 1] + 1))
            aspect_info['con_lca'] = find_inner_LCA(con_path_dict, aspect_range)

        choice_list = itertools.combinations(list(range(len(d['aspects']))), 2)
        aa_choice = []
        for first, second in choice_list:
            temp = {'select_idx': (first, second)}
            A_asp, B_asp = d['aspects'][first], d['aspects'][second]
            default_range = (A_asp['to'], B_asp['from'] - 1)
            word_range = get_word_range(A_asp['con_lca'], B_asp['con_lca'],
                                        con_path_dict, con_children, mapback, default_range)
            if word_range[0] >= n_tok or word_range[1] >= n_tok:
                stat['aa_dropped'] += 1
                continue
            temp['word_range'] = word_range
            temp['polarity_pair'] = (A_asp['polarity'], B_asp['polarity'])
            aa_choice.append(temp)
        d['aa_choice'] = aa_choice

        if checkpoint_every > 0 and (i + 1) % checkpoint_every == 0:
            _save_json(ckpt, data[:i + 1])

    _save_json(out_name, data)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    print('[done] %s -> %s' % (file_name, out_name))
    print('[stat] ' + '  '.join('%s=%d' % kv for kv in stat.items()))
    if stat['con_fallback'] or stat['dep_fallback']:
        print('[warn] fallback ratio: constituent %d/%d (%.2f%%), dependency %d/%d (%.2f%%)'
              % (stat['con_fallback'], stat['sent'],
                 100.0 * stat['con_fallback'] / max(1, stat['sent']),
                 stat['dep_fallback'], stat['sent'],
                 100.0 * stat['dep_fallback'] / max(1, stat['sent'])))


def verify_file(path, special_token=SPECIAL_TOKEN, max_show=3):
    """Check an already produced split file, or a directory that holds the
    splits: the production list is a legal preorder, the token order matches the
    terminals of con_mapnode, and the con_lca and aa_choice indices are inside
    the sentence. Both data layouts are understood, <split>.json and the older
    <split>_con_new.json."""
    sub_len = len(special_token)
    if os.path.isdir(path):
        files = []
        for split in DEFAULT_SPLITS:
            for name in ('%s.json' % split, '%s_con_new.json' % split):
                cand = os.path.join(path, name)
                if os.path.exists(cand):
                    files.append(cand)
                    break
    else:
        files = [path]

    all_ok = True
    for fn in files:
        with open(fn, 'r', encoding='utf-8') as f:
            data = json.load(f)
        n_asp = n_aa = 0
        bad_order = bad_align = bad_head = bad_lca = bad_aa = 0
        aa_inv = 0
        shown = 0
        for d in data:
            ch, cm = d.get('con_head'), d.get('con_mapnode')
            if not ch or not cm:
                bad_order += 1
                continue
            if not check_production_order(ch):
                bad_order += 1
                if shown < max_show:
                    print('  [order] illegal preorder: %s' % ' '.join(d['token'])[:60])
                    shown += 1
                continue
            mb = [i for i, w in enumerate(cm) if w[-sub_len:] != special_token]
            if len(mb) != len(d['token']):
                bad_align += 1
                continue
            path_dict, _kids = get_path_and_children_dict(ch)
            for i, h in enumerate(ch):
                if i not in path_dict or path_dict[i][0] != h:
                    bad_head += 1
                    break
            for a in d.get('aspects', []):
                n_asp += 1
                lca = a.get('con_lca')
                if lca is None or not (0 <= lca < len(cm)):
                    bad_lca += 1
                else:
                    rng = list(range(mb[a['from']], mb[a['to'] - 1] + 1))
                    if find_inner_LCA(path_dict, rng) != lca:
                        bad_lca += 1
            for ac in d.get('aa_choice', []):
                n_aa += 1
                w = ac.get('word_range', (0, -1))
                if w[0] > w[1]:
                    aa_inv += 1
                elif not (0 <= w[0] <= w[1] < len(d['token'])):
                    bad_aa += 1
        ok = (bad_order == bad_align == bad_head == bad_lca == bad_aa == 0)
        all_ok = all_ok and ok
        print('%s  %s' % ('[OK]  ' if ok else '[FAIL]', fn))
        print('       sentences=%d  aspects=%d  aa_pairs=%d (inverted %d) | '
              'bad_order=%d bad_align=%d bad_path=%d bad_con_lca=%d bad_aa_range=%d'
              % (len(data), n_asp, n_aa, aa_inv, bad_order, bad_align, bad_head, bad_lca, bad_aa))
    print('[verify] %s' % ('everything passed' if all_ok else 'problems found, fix the data before training'))
    return all_ok


def self_test(nlp_dep, nlp_con, data_dir, split='train', n=5, special_token=SPECIAL_TOKEN):
    """Pre-flight check: parse the first n sentences, shortest first, and print
    the Stanza constituency tree, the converted tree, the label sequence and the
    rebuilt bracket string, so that the conversion can be confirmed before a full
    pass. No file is written."""
    src = None
    for name in ('%s.json' % split, '%s_con_new.json' % split):
        cand = os.path.join(data_dir, name)
        if os.path.exists(cand):
            src = cand
            break
    if src is None:
        print('[self-test] %s does not exist' % os.path.join(data_dir, '%s.json' % split))
        return
    with open(src, 'r', encoding='utf-8') as f:
        data = json.load(f)
    data = sorted(data, key=lambda x: len(x['token']))

    all_ok = True
    for d in data[:n]:
        token = [t.replace('\xa0', '') for t in d['token']]
        print('=' * 78)
        print('token   :', ' '.join(token))
        try:
            doc = nlp_dep([token])
            words = doc.sentences[0].words
            print('deprel  :', [w.deprel for w in words])
            print('dep_head:', [w.head - 1 for w in words])
        except Exception as e:
            print('!! dependency parsing failed: %s' % e)
            all_ok = False
        try:
            doc_c = nlp_con([token])
            tree = doc_c.sentences[0].constituency
        except Exception as e:
            print('!! constituency parsing failed: %s' % e)
            all_ok = False
            continue
        if tree is None:
            print('!! the constituency tree is None')
            all_ok = False
            continue
        print('stanza  :', str(tree))
        root = tree if _label_of(tree) in ('ROOT', 'TOP') else _Wrap('ROOT', [tree])
        prods, leaf_texts, leaf_ok = tree_to_productions(root, token)
        con_head, con_mapnode = GetTree_heads(prods)
        con_mapnode = [x if isinstance(x, str) else str(x) + special_token for x in con_mapnode]
        print('mapnode :', con_mapnode)
        print('con_head:', con_head)
        print('rebuilt :', rebuild_tree(con_head, con_mapnode, special_token))

        stanza_labels, stanza_is_leaf = [], []

        def collect(node):
            ch = _child_list(node)
            stanza_labels.append(_label_of(node))
            stanza_is_leaf.append(len(ch) == 0)
            for c in ch:
                collect(c)

        collect(root)
        our_labels = [w[:-len(special_token)] if w[-len(special_token):] == special_token else w
                      for w in con_mapnode]
        order_ok = check_production_order(con_head)
        len_ok = (len(stanza_labels) == len(our_labels))
        struct_ok = len_ok and all(
            stanza_labels[i] == our_labels[i]
            for i in range(len(our_labels)) if not stanza_is_leaf[i])
        text_diff = [(stanza_labels[i], our_labels[i])
                     for i in range(min(len(stanza_labels), len(our_labels)))
                     if stanza_is_leaf[i] and stanza_labels[i] != our_labels[i]]
        print('terminals: %d (tokens %d) -> %s'
              % (len(leaf_texts), len(token), 'OK' if leaf_ok else 'FAIL'))
        print('preorder : %s' % ('OK' if order_ok else 'FAIL'))
        print('labels   : %s%s' % ('OK' if struct_ok else 'FAIL',
                                   '' if not text_diff else
                                   ' (%d terminal texts differ, which is PTB escaping and '
                                   'does not affect the alignment, for example %s)'
                                   % (len(text_diff), text_diff[:3])))
        if not struct_ok and len_ok:
            print('  stanza:', stanza_labels)
            print('  ours  :', our_labels)
        all_ok = all_ok and leaf_ok and order_ok and struct_ok
    print('=' * 78)
    print('[self-test] %s' % ('passed, the conversion is correct and a full pass can run'
                              if all_ok else 'failed, please send the output above to the developer'))


def split_source_path(dataset_dir, split):
    """Path of the input file of one split, or None when neither the plain name
    nor the older _con_new name exists."""
    for name in ('%s.json' % split, '%s_con_new.json' % split):
        cand = os.path.join(dataset_dir, name)
        if os.path.exists(cand):
            return cand
    return None


def split_output_path(dataset_dir, split, limit=0):
    """Path of the output file of one split. A limited run gets its own name so
    that a quick check never overwrites a complete file."""
    if limit > 0:
        return os.path.join(dataset_dir, '%s_limit%d.json' % (split, limit))
    return os.path.join(dataset_dir, '%s.json' % split)


def build_arg_parser():
    ap = argparse.ArgumentParser(
        description='Annotate the ABSA datasets of LSGAT with Stanza dependency and '
                    'constituency trees (pos, dep_head, dep_rels, con_head, '
                    'con_mapnode, con_lca, aa_choice).')
    ap.add_argument('--data-dir', default='data',
                    help='root directory that holds one subdirectory per dataset (default: data)')
    ap.add_argument('--datasets', nargs='+', default=list(DEFAULT_DATASETS),
                    help='dataset subdirectories to process (default: %s)'
                         % ' '.join(DEFAULT_DATASETS))
    ap.add_argument('--splits', nargs='+', default=list(DEFAULT_SPLITS),
                    help='splits to process (default: %s)' % ' '.join(DEFAULT_SPLITS))
    ap.add_argument('--out-dir', default='',
                    help='output root directory; every split is written to '
                         '<out-dir>/<dataset>/<split>.json. Empty means write back into '
                         '--data-dir (in place)')
    ap.add_argument('--limit', type=int, default=0,
                    help='process only the first N sentences of every split, for a quick '
                         'check (default: 0, no limit); the result is written to '
                         '<split>_limit<N>.json')
    ap.add_argument('--resume', action='store_true',
                    help='skip the sentences that already carry a pos field')
    ap.add_argument('--special-token', default=SPECIAL_TOKEN,
                    help='suffix appended to the non-terminal labels of con_mapnode '
                         '(default: %s)' % SPECIAL_TOKEN)
    ap.add_argument('--checkpoint-every', type=int, default=50,
                    help='write the partial file every N sentences and use it to resume an '
                         'interrupted run (default: 50)')
    ap.add_argument('--verify', action='store_true',
                    help='after processing, check the produced trees (con_head preorder, '
                         'con_mapnode terminal count, con_lca and aa_choice index ranges) '
                         'and print a short report')
    return ap


def main():
    args = build_arg_parser().parse_args()

    patch_torch_load()
    try:
        import stanza
    except ImportError:
        raise SystemExit(
            '[stanza] the stanza package is not installed, so the datasets cannot be '
            'annotated.\n'
            '    install it with: pip install stanza tqdm\n'
            '    download the English models once with: '
            'python -c "import stanza; stanza.download(\'en\')"')

    print('[stanza] initialising the Stanza pipelines (English, pretokenized) ...')
    common = dict(lang='en', tokenize_pretokenized=True, download_method=None)
    nlp_dep = stanza.Pipeline(processors='tokenize,pos,lemma,depparse', **common)
    nlp_con = stanza.Pipeline(processors='tokenize,pos,lemma,constituency', **common)
    print('[stanza] ready')

    out_root = args.out_dir if args.out_dir else args.data_dir
    produced = []
    for dataset in args.datasets:
        src_dir = os.path.join(args.data_dir, dataset)
        out_dir = os.path.join(out_root, dataset)
        if not os.path.isdir(src_dir):
            print('[skip] the dataset directory %s does not exist' % src_dir)
            continue
        print('[dataset] %s' % dataset)
        for split in args.splits:
            src = split_source_path(src_dir, split)
            if src is None:
                print('[skip] %s does not exist' % os.path.join(src_dir, '%s.json' % split))
                continue
            out = split_output_path(out_dir, split, args.limit)
            process_file(src, out, nlp_dep, nlp_con, special_token=args.special_token,
                         checkpoint_every=args.checkpoint_every, resume=args.resume,
                         limit=args.limit)
            produced.append(out)
        if os.path.abspath(src_dir) != os.path.abspath(out_dir):
            for name in ('vocab_tok.vocab', 'vocab_pol.vocab'):
                s = os.path.join(src_dir, name)
                if os.path.exists(s):
                    os.makedirs(out_dir, exist_ok=True)
                    shutil.copy(s, os.path.join(out_dir, name))
                    print('[copy] %s' % name)

    if args.verify:
        if not produced:
            print('[verify] nothing was processed, there is nothing to check')
        else:
            ok = True
            for path in produced:
                ok = verify_file(path, args.special_token) and ok
            print('[verify] %s' % ('the produced data passed every check' if ok
                                   else 'the produced data has problems, fix it before training'))
    print('[all done] the Stanza version of the data is in %s' % out_root)


if __name__ == '__main__':
    main()
