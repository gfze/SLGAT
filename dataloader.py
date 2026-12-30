import os 
import json
import torch 
import numpy as np 
from transformers import BertTokenizer
from collections import Counter

import copy 
import random 
import itertools 
from itertools import chain

from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import _SingleProcessDataLoaderIter, _MultiProcessingDataLoaderIter
from spans import *
from asg import *
from voting import *


EXCLUDED_LLM_FIELDS = {'gpt54sentimentfb'}

class ABSA_Dataset(Dataset):
    def __init__(self, args, file_name, vocab, tokenizer):
        super().__init__()

        self.variety = os.path.basename(os.path.dirname(file_name))

        with open(file_name,'r',encoding='utf-8') as f:
            raw_data = json.load(f)

            if args.need_preprocess:
                raw_data = self.process_raw(raw_data)
                new_file_name = file_name.replace('.json','_con.json')
                with open(new_file_name, 'w', encoding='utf-8') as f:
                    json.dump(raw_data,f)
                print('Saving to:', new_file_name)

        self.is_train = 'train' in os.path.basename(file_name)

        if getattr(args, 'use_prompt_feature', False):
            fields = set()
            for d in raw_data:
                for a in d['aspects']:
                    for k in a:
                        if 'sentiment' in k.lower() and k != 'polarity' and k not in EXCLUDED_LLM_FIELDS:
                            fields.add(k)
            args.llm_field_names = sorted(set(getattr(args, 'llm_field_names', [])) | fields)

        self.data = self.process(raw_data, vocab, args, tokenizer)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]


    def process_raw(self, data):
        pass


    def process(self, data, vocab, args, tokenizer):
        token_vocab = vocab['token']
        pol_vocab = vocab['polarity']

        processed = []
        max_len = args.max_len 
        CLS_id = tokenizer.convert_tokens_to_ids(["[CLS]"])
        SEP_id = tokenizer.convert_tokens_to_ids(["[SEP]"])
        MASK_id = tokenizer.mask_token_id
        sub_len = len(args.special_token)
        TEMPL_SENT_IS = tokenizer.convert_tokens_to_ids(['sentiment', 'is'])
        TEMPL_QMARK = tokenizer.convert_tokens_to_ids(['?'])


        for i, d in enumerate(data):
            tok = list(d['token'])
            dataall = d.copy()
            if args.lower:
                tok = [t.lower() for t in tok]


            text_raw_bert_indices, word_mapback, _ = text2bert_id(tok, tokenizer)

            text_raw_bert_indices = text_raw_bert_indices[:max_len]
            word_mapback = word_mapback[:max_len]

            length = word_mapback[-1] + 1

            bert_length = len(word_mapback)

            dep_head = list(d['dep_head'])[:length]
            dep_rels = list(d['dep_rels'])[:length]


            con_head = d['con_head']
            con_mapnode = d['con_mapnode']
            con_path_dict, con_children = get_path_and_children_dict(con_head)
            mapback = [ idx for idx ,word in enumerate(con_mapnode) if word[-sub_len: ]!= args.special_token]

            layers, influence_range, node2layerid = form_layers_and_influence_range(con_path_dict, mapback)

            spans = form_spans(layers, influence_range, length, con_mapnode)

            adj_i_oneshot = head_to_adj_oneshot(dep_head, length, d['aspects'])

            cd_adj = np.ones((length,length))
            if args.con_dep_conditional:
                father = 1
                if father in con_children and [con_mapnode[node] for node in con_children[father]].count('S[N]') > 1 and con_mapnode[father] == 'S[N]':
                    cd_span = spans[node2layerid[father]+1]
                    cd_adj = get_conditional_adj(father, length, cd_span, con_children, con_mapnode)

            adj_i_oneshot = adj_i_oneshot * cd_adj 

            bert_sequence_list = []
            bert_segments_ids_list = []
            label_list = []
            aspect_indi_list = []
            select_spans_list = []
            sub_matrix_list = []
            prompt_id_list = []
            prompt_vec_list = []
            prompt_correct_list = []
            sub_related_list = []


            for ai, aspect in enumerate(d['aspects']):
                asp = list(aspect['term'])
                asp_bert_ids, _, _ = text2bert_id(asp, tokenizer)

                tak = list(d['token'])
                a = aspect.copy()

                if args.lower:
                    tak = [t.lower() for t in tak]
                taklen = len(tak)
                aspect_length = aspect['to'] - aspect['from']

                aspect_from = aspect['from']
                aspect_to = aspect['to']

                _llm_field = getattr(args, 'llm_field', '')
                if _llm_field:
                    proms = clean_sentiment(a.get(_llm_field)) or 'neutral'
                else:
                    proms = vote_weighted(a, self.variety)

                prom_ss = []
                builder = AspectSyntaxGraphBuilder(dataall, aspect_index=ai)
                sub_related, sub_matrix = builder.build_subword_syntax_graph(0, 0, word_mapback, max_hops=2)
                sub_related_list.append(sub_related.astype(np.float32))

                label = aspect['polarity']

                aspect_indi = [0] * length 

                for pidx in range(aspect['from'], aspect['to']):
                    aspect_indi[pidx] = 1

                label = pol_vocab.stoi.get(label)

                aspect_range = list(range(mapback[aspect['from']], mapback[aspect['to']-1] + 1))

                con_lca = find_inner_LCA(con_path_dict, aspect_range)

                select_spans, span_indications = form_aspect_related_spans(con_lca, spans, con_mapnode, node2layerid, con_path_dict)

                select_spans = select_func(select_spans, args.max_num_spans, length)

                select_spans = [[x + 1 for x in span] for span in select_spans]

                phrase = aspect.get('prom', []) if not getattr(args, 'no_prom_boost', False) else []
                deprel = list(d.get('deprel', d.get('dep_rels', [])))
                pos = list(d.get('pos', ['NN'] * len(tok)))
                if getattr(args, 'no_dep_labels', False):
                    deprel = []
                if getattr(args, 'no_pos_labels', False):
                    pos = []
                select_spans, ress = prom_deprel_select(select_spans, phrase, deprel, pos, tok, aspect_from, aspect_to)

                pv = None
                if getattr(args, 'prompt_field_vec', False) and getattr(args, 'llm_field_names', None):
                    pv = [0.0] * (3 * len(args.llm_field_names))
                    for fi, fname in enumerate(args.llm_field_names):
                        lab = clean_sentiment(aspect.get(fname))
                        if lab:
                            pv[3 * fi + {'positive': 0, 'negative': 1, 'neutral': 2}[lab]] = 1.0

                prompt_sources = [proms]
                n_variants = getattr(args, 'prompt_variants', 1)
                if (self.is_train and getattr(args, 'use_prompt_feature', False)
                        and n_variants > 1 and getattr(args, 'llm_field_names', None)):
                    other_fields = [f for f in args.llm_field_names if f != 'dsv4fsentimentfb']
                    n_other = len(other_fields)
                    for k in range(1, n_variants):
                        if n_other == 0:
                            break
                        fname = other_fields[(ai + k) % n_other]
                        lab = clean_sentiment(aspect.get(fname))
                        prompt_sources.append(lab if lab else proms)

                for p in prompt_sources:
                    prompt_id = {'positive': 0, 'negative': 1, 'neutral': 2}.get(p, 2)
                    prompt_correct = 1.0 if p == aspect['polarity'] else 0.0

                    prom_idsen = tokenizer.convert_tokens_to_ids(p)
                    pp = getattr(args, 'prompt_position', 0)
                    pt = getattr(args, 'prompt_template', 0)
                    if getattr(args, 'no_prompt_token', False):
                        bert_sequence = CLS_id + text_raw_bert_indices + SEP_id + asp_bert_ids + SEP_id
                        bert_segments_ids = [0] * (bert_length + 2) + [1] * (len(asp_bert_ids) + 1)
                    elif pp == 1:
                        bert_sequence = CLS_id + text_raw_bert_indices + SEP_id + [prom_idsen] + asp_bert_ids + SEP_id
                        bert_segments_ids = [0] * (bert_length + 2) + [1] * (len(asp_bert_ids) + 1 + 1)
                    elif pp == 2:
                        bert_sequence = CLS_id + [prom_idsen] + text_raw_bert_indices + SEP_id + asp_bert_ids + SEP_id
                        bert_segments_ids = [0] * (bert_length + 3) + [1] * (len(asp_bert_ids) + 1)
                    elif pp == 3:
                        bert_sequence = CLS_id + text_raw_bert_indices + SEP_id + [prom_idsen] + SEP_id + asp_bert_ids + SEP_id
                        bert_segments_ids = [0] * (bert_length + 2) + [1] * (1 + 1 + len(asp_bert_ids) + 1)
                    elif pt == 1:
                        tail = TEMPL_SENT_IS + [prom_idsen]
                        bert_sequence = CLS_id + text_raw_bert_indices + SEP_id + asp_bert_ids + tail + SEP_id
                        bert_segments_ids = [0] * (bert_length + 2) + [1] * (len(asp_bert_ids) + len(tail) + 1)
                    elif pt == 2:
                        tail = [prom_idsen] + TEMPL_QMARK
                        bert_sequence = CLS_id + text_raw_bert_indices + SEP_id + asp_bert_ids + tail + SEP_id
                        bert_segments_ids = [0] * (bert_length + 2) + [1] * (len(asp_bert_ids) + len(tail) + 1)
                    else:
                        bert_sequence = CLS_id + text_raw_bert_indices + SEP_id + asp_bert_ids + [prom_idsen] + SEP_id
                        bert_segments_ids = [0] * (bert_length + 2) + [1] * (len(asp_bert_ids) + 1 + 1)
                    bert_sequence = bert_sequence[:max_len+4]
                    bert_segments_ids = bert_segments_ids[:max_len+4]

                    label_list.append(label)
                    aspect_indi_list.append(aspect_indi)
                    bert_sequence_list.append(bert_sequence)
                    bert_segments_ids_list.append(bert_segments_ids)
                    prompt_id_list.append(prompt_id)
                    prompt_correct_list.append(prompt_correct)
                    if pv is not None:
                        prompt_vec_list.append(pv)
                    select_spans_list.append(select_spans)
                    sub_matrix_list.append(sub_matrix)

            _all_pairs = (not args.is_filtered) or getattr(args, 'aa_all_pairs', False)
            choice_list = (list(itertools.combinations(list(range(len(d['aspects']))), 2))
                           if _all_pairs else
                           [(idx, idx + 1) for idx in range(len(d['aspects']) - 1)])

            aa_choice_inner_bert_id_list = []
            aa_pair_idx_list = []
            aa_pair_rel_list = []
            aspect0_pols = [a['polarity'] for a in d['aspects']]

            num_aspects = len(d['aspects'])

            cnum = num_aspects  + len(choice_list)
            aa_graph = np.zeros((cnum, cnum))
            cnt = 0

            for aa_info in d['aa_choice']:
                select_ = (aa_info['select_idx'][0], aa_info['select_idx'][1])

                if select_ in choice_list:
                    first = aa_info['select_idx'][0]
                    second = aa_info['select_idx'][1]

                    word_range = aa_info['word_range']
                    if word_range[0] <= word_range[-1]:
                        _idx = list(range(word_range[0], word_range[-1] + 1))
                        if getattr(args, 'aa_span_excl_asp', False):
                            _foreign = set()
                            for _k, _a in enumerate(d['aspects']):
                                if _k in (first, second):
                                    continue
                                _foreign.update(range(_a['from'], _a['to']))
                            _idx = [p for p in _idx if p not in _foreign]
                        select_words = [d['token'][p] for p in _idx] if _idx else ['and']
                    else:
                        select_words = ['and']

                    aa_raw_bert_ids, _, _ = text2bert_id(select_words, tokenizer)
                    aa_raw_bert_ids = aa_raw_bert_ids[:max_len]

                    if args.aa_graph_version == 1:
                        if first % 2 == 0:
                            aa_graph[cnt + num_aspects][first] = 1 
                            aa_graph[second][cnt + num_aspects] = 1
                        else:
                            aa_graph[cnt + num_aspects][second] = 1
                            aa_graph[first][cnt + num_aspects] = 1
                    else:
                        aa_graph[cnt + num_aspects][first] = 1
                        aa_graph[second][cnt + num_aspects] = 1


                    if args.aa_graph_self:
                        aa_graph[first][first] = 1 
                        aa_graph[second][second] = 1
                        aa_graph[cnt + num_aspects][cnt + num_aspects] = 1 


                    aa_choice_inner_bert_id_list.append(CLS_id + aa_raw_bert_ids + SEP_id)
                    aa_pair_idx_list.append([first, second])
                    aa_pair_rel_list.append(1.0 if aspect0_pols[first] != aspect0_pols[second] else 0.0)

                    cnt += 1

            processed += [
                (
                    length, bert_length, word_mapback,
                    adj_i_oneshot, aa_graph,
                    bert_sequence_list, bert_segments_ids_list, aspect_indi_list, select_spans_list,
                    aa_choice_inner_bert_id_list, sub_matrix_list, aa_pair_idx_list, aa_pair_rel_list,
                    prompt_id_list, prompt_vec_list, prompt_correct_list, sub_related_list, label_list
                )
            ]

        return processed

def ABSA_collate_fn(batch):
    batch_size = len(batch)
    batch = list(zip(*batch))

    lens = batch[0]

    (length_, bert_length_, word_mapback_,
    adj_i_oneshot_, aa_graph_,
    bert_sequence_list_, bert_segments_ids_list_, 
    aspect_indi_list_, select_spans_list_,
    aa_choice_inner_bert_id_list_, 
    sub_matrix, aa_pair_idx_list_, aa_pair_rel_list_, prompt_id_list_, prompt_vec_list_, prompt_correct_list_, sub_related_list_, label_list_) = batch

    max_lens = max(lens)
    length = torch.LongTensor(length_)
    bert_length = torch.LongTensor(bert_length_)
    word_mapback = get_long_tensor(word_mapback_, batch_size)

    adj_oneshot = np.zeros((batch_size, max_lens, max_lens), dtype=np.float32)
    for idx in range(batch_size):
        mlen = adj_i_oneshot_[idx].shape[0]
        adj_oneshot[idx,:mlen,:mlen] = adj_i_oneshot_[idx]
    adj_oneshot = torch.FloatTensor(adj_oneshot)

    map_AS = [[idx] * len(a_i) for idx, a_i in enumerate(bert_sequence_list_)]
    map_AS_idx = [range(len(a_i)) for a_i in bert_sequence_list_]


    map_AS = torch.LongTensor([m for m_list in map_AS for m in m_list])
    map_AS_idx = torch.LongTensor([m for m_list in map_AS_idx for m in m_list])

    as_batch_size = len(map_AS)

    bert_sequence = [p for p_list in bert_sequence_list_ for p in p_list]
    bert_sequence = get_long_tensor(bert_sequence, as_batch_size)

    bert_segments_ids = [p for p_list in bert_segments_ids_list_ for p in p_list]
    bert_segments_ids = get_long_tensor(bert_segments_ids, as_batch_size)

    aspect_indi = [p for p_list in aspect_indi_list_ for p in p_list]
    aspect_indi = get_long_tensor(aspect_indi, as_batch_size)

    con_spans_list = [p for p_list in select_spans_list_ for p in p_list]
    max_num_spans = max([len(p) for p in con_spans_list])
    con_spans = np.zeros((as_batch_size, max_num_spans, max_lens), dtype=np.int64)
    for idx in range(as_batch_size):
        mlen = len(con_spans_list[idx][0])
        con_spans[idx,:,:mlen] = con_spans_list[idx]
    con_spans = torch.LongTensor(con_spans)

    sub_matrix_ = np.zeros((as_batch_size, max_lens, max_lens), dtype=np.int64)
    row = 0
    for m_list in sub_matrix:
        for m in m_list:
            mlen = m.shape[0]
            sub_matrix_[row, :mlen, :mlen] = m
            row += 1
    assert row == as_batch_size, 'sub_matrix row count mismatch'
    sub_matrix_ = torch.LongTensor(sub_matrix_)

    prompt_id = torch.LongTensor([pid for p_list in prompt_id_list_ for pid in p_list])

    prompt_correct = torch.FloatTensor([pc for p_list in prompt_correct_list_ for pc in p_list])

    if prompt_vec_list_ and prompt_vec_list_[0]:
        prompt_vec = torch.FloatTensor([pv for p_list in prompt_vec_list_ for pv in p_list])
    else:
        prompt_vec = torch.zeros((as_batch_size, 0))

    label = torch.LongTensor([sl for sl_list in label_list_ for sl in sl_list if isinstance(sl, int)])

    aspect_num = [len(a_i) for a_i in bert_sequence_list_]
    max_aspect_num = max(aspect_num)

    if (max_aspect_num > 1):
        aa_graph_size = [int(g.shape[0]) if getattr(g, 'shape', None) else 1 for g in aa_graph_]
        aa_graph_size = [max(1, s) for s in aa_graph_size]
        max_graph_size = max(aa_graph_size)
        aa_graph_length = torch.LongTensor(aa_graph_size)
        aa_graph = np.zeros((batch_size, max_graph_size, max_graph_size))

        for idx in range(batch_size):
            cnum = int(aa_graph_length[idx].item())
            if aa_graph_[idx].shape == (cnum, cnum):
                aa_graph[idx, :cnum, :cnum] = aa_graph_[idx]
            else:
                aa_graph[idx, :cnum, :cnum] = np.eye(cnum, dtype=np.float32)
        aa_graph = torch.LongTensor(aa_graph)
    else:
        aa_graph_length = torch.LongTensor([])
        aa_graph = torch.LongTensor([])

    aa_choice = [m for m_list in aa_choice_inner_bert_id_list_ for m in m_list]
    aa_batch_size = len(aa_choice)

    if aa_batch_size > 0:
        map_AA = [[idx] * len(a_i) for idx, a_i in enumerate(aa_choice_inner_bert_id_list_)]
        map_AA = torch.LongTensor([m for m_list in map_AA for m in m_list])

        map_AA_idx = torch.LongTensor([m + aspect_num[i]
                                       for i, a_i in enumerate(aa_choice_inner_bert_id_list_)
                                       for m in range(len(a_i))])


        aa_choice_inner_bert_id = [m for m_list in aa_choice_inner_bert_id_list_ for m in m_list if len(m) > 0]
        aa_choice_inner_bert_length = torch.LongTensor([len(m) - 2 for m in aa_choice_inner_bert_id])
        aa_choice_inner_bert_id = get_long_tensor(aa_choice_inner_bert_id, aa_batch_size)


    else:
        map_AA = torch.LongTensor([])
        map_AA_idx = torch.LongTensor([])

        aa_choice_inner_bert_id = torch.LongTensor([])
        aa_choice_inner_bert_length = torch.LongTensor([])


    aa_pair_idx = torch.LongTensor([p for p_list in aa_pair_idx_list_ for p in p_list]).view(-1, 2)

    aa_pair_rel = torch.FloatTensor([r for p_list in aa_pair_rel_list_ for r in p_list])

    sub_related_ = np.zeros((as_batch_size, max_lens), dtype=np.float32)
    row = 0
    for p_list in sub_related_list_:
        for arr in p_list:
            mlen = arr.shape[0]
            sub_related_[row, :mlen] = arr
            row += 1
    assert row == as_batch_size, 'sub_related row count mismatch'
    sub_related_ = torch.FloatTensor(sub_related_)

    return (
        length, bert_length, word_mapback, adj_oneshot,
        aa_graph, aa_graph_length,
        map_AS, map_AS_idx,
        bert_sequence, bert_segments_ids,
        aspect_indi, con_spans,
        map_AA, map_AA_idx,
        aa_choice_inner_bert_id, aa_choice_inner_bert_length,
        sub_matrix_, sub_related_, prompt_id, prompt_vec, aa_pair_idx, prompt_correct, aa_pair_rel, label
    )


def text2bert_id(token, tokenizer):
    re_token = []
    word_mapback = []
    word_split_len = []
    for idx, word in enumerate(token):
        temp = tokenizer.tokenize(word)
        re_token.extend(temp)
        word_mapback.extend([idx] * len(temp))
        word_split_len.append(len(temp))
    re_id = tokenizer.convert_tokens_to_ids(re_token)
    return re_id ,word_mapback, word_split_len

class ABSA_DataLoader(DataLoader):
    def __init__(self, dataset, sort_key, sort_bs_num=None, is_shuffle=True, **kwargs):
        assert isinstance(dataset.data, list)
        super().__init__(dataset,**kwargs)
        self.sort_key = sort_key
        self.sort_bs_num = sort_bs_num
        self.is_shuffle = is_shuffle

    def __iter__(self):
        if self.is_shuffle:
            self.dataset.data = self.block_shuffle(self.dataset.data, self.batch_size, self.sort_bs_num, self.sort_key, self.is_shuffle)

        if self.num_workers == 0:
            return _SingleProcessDataLoaderIter(self)
        else:
            return _MultiProcessingDataLoaderIter(self)

    @staticmethod
    def block_shuffle(data, batch_size, sort_bs_num, sort_key, is_shuffle):
        random.shuffle(data)
        data = sorted(data, key = sort_key)
        batch_data = [data[i : i + batch_size] for i in range(0,len(data),batch_size)]
        batch_data = [sorted(batch, key = sort_key) for batch in batch_data]
        if is_shuffle:
            random.shuffle(batch_data)
        batch_data = list(chain(*batch_data))
        return batch_data

def get_long_tensor(tokens_list, batch_size):
    token_len = max(len(x) for x in tokens_list)
    tokens = torch.LongTensor(batch_size, token_len).fill_(0)
    for i, s in enumerate(tokens_list):
        tokens[i, : len(s)] = torch.LongTensor(s)
    return tokens


def get_float_tensor(tokens_list, batch_size):
    token_len = max(len(x) for x in tokens_list)
    tokens = torch.FloatTensor(batch_size, token_len).fill_(0)
    for i, s in enumerate(tokens_list):
        tokens[i, : len(s)] = torch.FloatTensor(s)
    return tokens


def sort_all(batch, lens):
    unsorted_all = [lens] + [range(len(lens))] + list(batch)
    sorted_all = [list(t) for t in zip(*sorted(zip(*unsorted_all), reverse=True))]
    return sorted_all[2:], sorted_all[1]

def choose_tree(tok, dep_head, dep_rels, aspect_from, aspect_to):
    prom = []
    res = 0
    aspect_end = aspect_to
    for i in range(aspect_end, min(aspect_end + 3, len(tok))):
        if dep_head[i] >= aspect_from and dep_head[i] < min(aspect_end + 3, len(tok)):
            if dep_rels[i] in ['advmod', 'ccomp', 'dobj', 'nsubj', 'dep']:
                prom.append(tok[i])
    if not prom:
        res = 1
    return prom, res
def get_shape(lst):
    if not isinstance(lst, list):
        return []
    if not lst:
        return [0]
    return [len(lst)] + get_shape(lst[0])


EA_DEP_LABELS = ('nsubj',)
EA_POS_TAGS = ('RB',)


def _ea_bump(select_spans, matrix_size, idx):
    if not 0 <= idx < matrix_size:
        return
    for row in select_spans:
        row[idx] = row[idx] + 1.0


def prom_deprel_select(select_spans, phrase, deprel, pos, tokens, start, end):
    phrase_tokens = phrase.strip().strip("'\"").lower().split() if isinstance(phrase, str) else []
    if phrase_tokens and phrase_tokens[0] in ('none', 'n/a'):
        phrase_tokens = []

    phrase_length = len(phrase_tokens)
    matrix_size = len(tokens)
    emp = 0
    res = 0

    phrase_start = -1
    if phrase_length > 0:
        for i in range(len(tokens) - phrase_length + 1):
            if tokens[i:i + phrase_length] == phrase_tokens:
                phrase_start = i
                break
    if phrase_start != -1:
        for i in range(max(0, phrase_start), min(matrix_size, (phrase_start + phrase_length))):
            _ea_bump(select_spans, matrix_size, i)

    dep_hits = [i for i, rel in enumerate(deprel) if rel in EA_DEP_LABELS]
    if not dep_hits:
        emp = 1
    try:
        for idx in dep_hits:
            _ea_bump(select_spans, matrix_size, idx)
    except Exception:
        print(matrix_size)
        print(get_shape(select_spans))

    for idx in [i for i, p in enumerate(pos) if p in EA_POS_TAGS]:
        _ea_bump(select_spans, matrix_size, idx)

    return select_spans, res

def clean_sentiment(sent_str):
    if not isinstance(sent_str, str):
        return None
    s = sent_str.strip().strip("'\"").lower()
    if s in ['positive', 'pos']:
        return 'positive'
    elif s in ['negative', 'neg']:
        return 'negative'
    elif s in ['neutral', 'neu']:
        return 'neutral'
    else:
        return None

def get_voting_input(data):
    aspects = data['aspects']
    all_sentiments = []
    for aspect in aspects:
        sentiments = []
        for key, val in aspect.items():
            if key.endswith('sentiment') and key != 'polarity':
                cleaned = clean_sentiment(val)
                if cleaned:
                    sentiments.append(cleaned)
        all_sentiments.append(sentiments)
    return all_sentiments

def majority_vote_sentiment(data_row, sentiment_fields, weights=None):
    votes = Counter()
    weight_sum = 0.0
    valid_count = 0

    for field in sentiment_fields:
        if field in data_row:
            raw = data_row[field]
            cleaned = clean_sentiment(raw)
            if cleaned:
                w = weights.get(field, 1.0) if weights else 1.0
                votes[cleaned] += w
                weight_sum += w
                valid_count += 1

    if not votes:
        return 'neutral', 0.0, {}

    max_votes = max(votes.values())
    top_categories = [cat for cat, v in votes.items() if v == max_votes]

    priority = {'negative': 3, 'positive': 2, 'neutral': 1}
    final_sentiment = max(top_categories, key=lambda cat: priority.get(cat, 0))

    confidence = max_votes / weight_sum if weight_sum > 0 else 0.0

    return final_sentiment, confidence, dict(votes)
