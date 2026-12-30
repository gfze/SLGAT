import argparse
import sys
import six
from vocab import Vocab
from dataloader import ABSA_Dataset, ABSA_DataLoader, ABSA_collate_fn, EXCLUDED_LLM_FIELDS

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler


def get_parameter():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--data_dir', type=str, default='../data/laptop1f1')
    parser.add_argument('--vocab_dir', type=str, default='../data/laptop1f1')

    parser.add_argument('--num_class', type=int, default=3, help='Num of sentiment class.')

    parser.add_argument('--rnn_hidden_dim', type=int, default=200, help='rnn hidden dim.')
    parser.add_argument("--rnn_layers", type=int, default=1, help="Number of rnn layers in aa module.")
    parser.add_argument('--bidirect', default=True, help='bidirectional rnn')

    parser.add_argument('--bert_hidden_dim', type=int, default=768, help='bert dim.')
    parser.add_argument('--hidden_dim', type=int, default=200)
    parser.add_argument('--bert_path', type=str, default='bert-base-uncased',
                        help='BERT model name or local directory')

    parser.add_argument('--input_dropout', type=float, default=0.2, help='input dropout rate.')
    parser.add_argument('--layer_dropout', type=float, default=0.1, help='layer dropout rate.')
    parser.add_argument('--attn_dropout', type=float, default=0.1, help='self-attention layer dropout rate.')

    parser.add_argument('--lower', default=True, help='lowercase all words.')
    parser.add_argument('--need_preprocess', default=False, help='need parse data.')

    parser.add_argument('--lr', type=float, default=3e-5, help='learning rate.')
    parser.add_argument('--bert_lr', type=float, default=3e-5, help='learning rate for bert.')
    parser.add_argument('--l2', type=float, default=1e-5, help='weight decay rate.')

    parser.add_argument('--num_encoder_layer', type=int, default=3, help='Number of graph layers.')
    parser.add_argument('--num_epoch', type=int, default=20, help='Number of total training epochs.')
    parser.add_argument('--max_patience', type=int, default=20, help='max patience in training')
    parser.add_argument('--batch_size', type=int, default=32, help='Training batch size.')
    parser.add_argument('--log_step', type=int, default=16, help='Print log every k steps.')

    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--max_len', type=int, default=100)

    parser.add_argument('--average_mapback', default=True, action='store_true')
    parser.add_argument('--no_average_mapback', dest='average_mapback', action='store_false', help='turn off average the subword states of a word into the word state')

    parser.add_argument('--leaf2root', default=False, action='store_true')
    parser.add_argument('--root2leaf', default=False, action='store_true')

    parser.add_argument('--con_dep_version', default='con_dot_dep', type=str)
    parser.add_argument('--con_dep_conditional', default=True, action='store_true')
    parser.add_argument('--no_con_dep_conditional', dest='con_dep_conditional', action='store_false', help='turn off conditional adjacency built from the constituent tree')

    parser.add_argument('--attn_head', type=int, default=2)
    parser.add_argument('--syntactic_attn_head', type=int, default=0,
                        help='heads of the syntactic graph encoder; 0 = same as --attn_head')
    parser.add_argument('--max_num_spans', type=int, default=3)
    parser.add_argument('--special_token', default='[N]')
    parser.add_argument('--adj_span_version', type=int, default=0)

    parser.add_argument('--aa_graph_version', type=int, default=1, help='for aspect graph')
    parser.add_argument('--aspect_graph_num_layer', default=1, type=int, help='for aspect_graph')
    parser.add_argument('--aspect_graph_encoder_version', default=1, type=int, help='for aspect_graph')
    parser.add_argument('--aa_graph_self', default=True, action='store_true', help='for aspect graph')
    parser.add_argument('--no_aa_graph_self', dest='aa_graph_self', action='store_false', help='turn off the self-loop of an AA node in the aspect graph')

    parser.add_argument('--plus_AA', default=True, action='store_true', help='if add AA module')
    parser.add_argument('--no_plus_AA', dest='plus_AA', action='store_false', help='turn off cross-aspect interaction module')
    parser.add_argument('--is_filtered', default=True, help='neighboring aspects pairs')
    parser.add_argument('--aa_all_pairs', default=False, action='store_true',
                        help='connect all aspect pairs in the AA graph instead of only the adjacent pairs')
    parser.add_argument('--aa_span_excl_asp', default=False, action='store_true',
                        help='drop the words of the other aspects from the span used to build an AA node '
                             '(only has an effect together with --aa_all_pairs)')
    parser.add_argument('--is_average', default=True, help='average word vector')
    parser.add_argument('--sort_key_idx', default=0, help='sort idx')
    parser.add_argument('--borrow_encoder', default=True, action='store_true',
                        help='if inter-context module share the same context encoder with intra-context module')
    parser.add_argument('--no_borrow_encoder', dest='borrow_encoder', action='store_false', help='turn off share the context encoder with the intra-context module')

    parser.add_argument('--label_smoothing', type=float, default=0.0, help='label smoothing factor')
    parser.add_argument('--graph_weight_init', type=float, default=0.5, help='initial gate weight for graph fusion')

    parser.add_argument('--use_prompt_feature', default=True, action='store_true',
                        help='concatenate the LLM prompt label as a learnable embedding to the classifier input')
    parser.add_argument('--no_use_prompt_feature', dest='use_prompt_feature', action='store_false', help='turn off concatenate the LLM prior embedding to the classifier input')
    parser.add_argument('--prompt_emb_dim', type=int, default=256, help='prompt embedding dimension')
    parser.add_argument('--aa_fusion_gate', default=False, action='store_true',
                        help='use an adaptive gate for the AA fusion (gate*AA + (1-gate)*intra) '
                             'instead of a fixed sum')
    parser.add_argument('--aa_gate_mode', type=str, default='convex',
                        choices=['convex', 'residual'],
                        help='form of the AA fusion gate: convex or residual')
    parser.add_argument('--aa_gate_init', type=float, default=0.0,
                        help='initial bias of the fusion gate, that is its value after the sigmoid')
    parser.add_argument('--aa_attn_pool', default=False, action='store_true',
                        help='use aspect-conditioned attention pooling instead of sum pooling '
                             'for the AA inner context')
    parser.add_argument('--freeze_bert_layers', type=int, default=4,
                        help='freeze the first N BERT encoder layers and fine-tune only the last 12-N '
                             'layers and the pooler; 0 means no layer is frozen')
    parser.add_argument('--prompt_judge', default=True, action='store_true',
                        help='prompt judge head: decide per sample whether the prompt is correct and gate '
                             'the prompt channel to 0 when it is not')
    parser.add_argument('--no_prompt_judge', dest='prompt_judge', action='store_false', help='turn off judge head that estimates the reliability of the prior')
    parser.add_argument('--judge_loss_weight', type=float, default=0.5,
                        help='weight of the prompt_judge auxiliary loss')
    parser.add_argument('--prompt_variants', type=int, default=1,
                        help='number of prompt variants per aspect: 1 keeps the real voted prompt, further '
                             'variants use the labels of other LLM fields as pseudo prompts')
    parser.add_argument('--prompt_field_vec', default=False, action='store_true',
                        help='concatenate one-hot vectors of all LLM sentiment fields to the classifier input')
    parser.add_argument('--no_prom_boost', default=False, action='store_true',
                        help='disable the span position boost of the aspect prom keywords')
    parser.add_argument('--exp_tag', type=str, default='',
                        help='experiment tag appended to the checkpoint file name')
    parser.add_argument('--gat_edge_weight', default=False, action='store_true',
                        help='learnable GAT edge weights: one scalar bias per span level, initially 0')
    parser.add_argument('--gat_fix_norm', default=False, action='store_true',
                        help='replace the double LayerNorm residual chain of the GAT transformer '
                             'with standard post-LN')
    parser.add_argument('--raga', default=True, action='store_true',
                        help='enable RAGA: the graph encoder builds its attention mask from relation-typed '
                             'edge sets (constituent span edges, dependency arcs, self loops)')
    parser.add_argument('--no_raga', dest='raga', action='store_false',
                        help='turn off RAGA and fall back to a single binary attention mask')
    parser.add_argument('--raga_bias', default=True, action='store_true',
                        help='on top of RAGA, add a per-relation-type bias and a token distance bias, '
                             'both initially 0; this introduces new parameters')
    parser.add_argument('--no_raga_bias', dest='raga_bias', action='store_false',
                        help='keep the relation-typed edge sets of RAGA but drop its learnable biases, '
                             'so that no parameter is added to the graph encoder')
    parser.add_argument('--raga_warmup', type=int, default=4,
                        help='number of warm-up epochs for --raga_bias: the biases stay frozen for the '
                             'first N epochs and are trained from epoch N+1')
    parser.add_argument('--raga_types', type=str, default='con,dep,self',
                        help='relation types that take part in the bias, comma separated: '
                             'con = constituent span edges, dep = dependency arcs, self = self loops')
    parser.add_argument('--raga_no_dist', default=False, action='store_true',
                        help='disable the RAGA token distance bias (ablation)')
    parser.add_argument('--raga_self_loop', default=False, action='store_true',
                        help='RAGA self-loop convention: rows with an empty neighbourhood keep only '
                             'the self loop instead of unmasking the whole row')
    parser.add_argument('--raga_no_self_loop', default=False, action='store_true',
                        help='explicitly disable the self-loop convention, which is the default anyway')
    parser.add_argument('--aa_rel_loss', default=False, action='store_true',
                        help='AA polarity relation auxiliary loss: predict whether two aspects have '
                             'different polarity')
    parser.add_argument('--aa_rel_loss_weight', type=float, default=0.5,
                        help='weight of the AA polarity relation auxiliary loss')
    parser.add_argument('--attr_loss', default=True, action='store_true',
                        help='aspect-specific faithfulness loss: masking the evidence edges of an aspect '
                             'must clearly drop the confidence of its gold class')
    parser.add_argument('--no_attr_loss', dest='attr_loss', action='store_false', help='turn off aspect-specific faithfulness loss')
    parser.add_argument('--attr_loss_weight', type=float, default=0.5,
                        help='weight of the attr_loss term')
    parser.add_argument('--attr_margin', type=float, default=0.15,
                        help='margin of the faithfulness loss: a confidence drop below this margin '
                             'produces a loss')
    parser.add_argument('--mask_token_id', type=int, default=103,
                        help='[MASK] token id (103 for bert-base-uncased; train.py overwrites it '
                             'with the tokenizer value)')
    parser.add_argument('--class_weight', type=float, nargs=3, default=None,
                        help='cross entropy weights of the three classes neutral/positive/negative, '
                             'disabled by default')
    parser.add_argument('--fgm_eps', type=float, default=0.0,
                        help='perturbation size of the FGM adversarial training, 0 disables it')
    parser.add_argument('--lr_scheduler', type=int, default=0,
                        help='LR schedule: 0 = constant, 1 = warmup + cosine, 2 = warmup + linear')
    parser.add_argument('--lr_warmup_ratio', type=float, default=0.1,
                        help='fraction of warmup steps, used together with --lr_scheduler')
    parser.add_argument('--save_attn', default=False, action='store_true',
                        help='debug: save attention weights and inputs to npy at every step')
    parser.add_argument('--sent_span', default=False, action='store_true',
                        help='sentiment span attention: locate the sentiment words inside the syntactic '
                             'neighbourhood of the aspect and attribute the prediction to that aspect')
    parser.add_argument('--prompt_position', type=int, default=0,
                        help='position of the prompt (dsv4fsentimentfb) in the BERT input: 0 = after the '
                             'aspect, 1 = before the aspect, 2 = right after CLS, 3 = separate segment')
    parser.add_argument('--supcon_weight', type=float, default=0.0,
                        help='weight of the supervised contrastive loss on the class boundaries')
    parser.add_argument('--supcon_temp', type=float, default=0.1,
                        help='temperature tau of the supervised contrastive loss')
    parser.add_argument('--focal_gamma', type=float, default=0.0,
                        help='gamma of the focal loss, 0 disables it and 1 to 2 focuses on hard samples')
    parser.add_argument('--empty_cache_steps', type=int, default=30,
                        help='call torch.cuda.empty_cache() every N steps to return memory to the '
                             'pool, 0 disables it')
    parser.add_argument('--prompt_template', type=int, default=0,
                        help='prompt wrapping template, used with position 0: 0 = bare word aspect [prom], '
                             '1 = context aspect sentiment is [prom], 2 = question aspect [prom] ?')
    parser.add_argument('--llm_distill_weight', type=float, default=0.0,
                        help='weight of the LLM soft label distillation, 0 disables it')
    parser.add_argument('--llm_distill_alpha', type=float, default=0.5,
                        help='confidence alpha of the LLM label in the soft target, the remaining '
                             'probability is spread over the other classes')
    parser.add_argument('--llm_distill_temp', type=float, default=1.0,
                        help='distillation temperature T, T > 1 softens the distribution')
    parser.add_argument('--no_prompt_token', default=True, action='store_true',
                        help='the input sequence carries no LLM prompt token; the LLM knowledge enters '
                             'only through the soft label distillation used during training')
    parser.add_argument('--prompt_token', dest='no_prompt_token', action='store_false', help='put the LLM prompt token into the input sequence')
    parser.add_argument('--llm_mtl_weight', type=float, default=0.0,
                        help='weight of the LLM label multi-task auxiliary supervision, which shares the '
                             'encoder and drops the auxiliary head at inference')
    parser.add_argument('--soft_prompt', default=True, action='store_true',
                        help='LLM soft prompt: encode the LLM prior as k learnable continuous vectors')
    parser.add_argument('--no_soft_prompt', dest='soft_prompt', action='store_false', help='turn off encode the LLM prior as k continuous prompt vectors')
    parser.add_argument('--soft_prompt_len', type=int, default=2,
                        help='number of soft prompt vectors k, used together with --soft_prompt')
    parser.add_argument('--soft_prompt_pos', type=int, default=1,
                        help='soft prompt insertion position: 1 = before the SEP at the end of the '
                             'aspect segment, 0 = right after [CLS]')
    parser.add_argument('--disable_llm', default=False, action='store_true',
                        help='completely disable the LLM channel: no prompt embedding and no judge head, '
                             'for a zero-LLM baseline')
    parser.add_argument('--no_syntactic_graph', default=False, action='store_true',
                        help='ablation without the syntactic graph: skip the syntactic graph encoder '
                             'and fuse the BERT representation only')
    parser.add_argument('--no_dep_labels', default=False, action='store_true',
                        help='ablation without dependency labels: do not use the dependency relation '
                             'to boost spans')
    parser.add_argument('--no_pos_labels', default=False, action='store_true',
                        help='ablation without POS labels: do not use the POS tag to boost spans')

    parser.add_argument('--dataset', type=str, default='Laptops', help='dataset name')
    parser.add_argument('--llm_field', type=str, default='',
                        help='name of the LLM field that provides the prior used by the soft prompt and '
                             'the judge gate (dssentiment, g5sentiment, dsv4sentiment, dsv4sentimentfb, '
                             'ge31sentiment, ...); empty keeps the paper default')
    parser.add_argument('--train_file', type=str, default='train.json',
                        help='training data file name')
    parser.add_argument('--valid_file', type=str, default='valid.json',
                        help='validation data file name')
    parser.add_argument('--test_file', type=str, default='test.json',
                        help='test data file name')
    parser.add_argument('--init_checkpoint', type=str, default='',
                        help='initialize the weights from this checkpoint')

    args = parser.parse_args()

    return args


def print_arguments(args):
    print('-----------  Configuration Arguments -----------')
    for arg, value in sorted(six.iteritems(vars(args))):
        print('%s: %s' % (arg, value))
    print('------------------------------------------------')


def totally_parameters(model):
    n_params = sum([p.nelement() for p in model.parameters()])
    return n_params


def load_vocab(args):
    print('Loading vocab...')

    vocab = {
        'token': Vocab.load_vocab(args.vocab_dir + '/vocab_tok.vocab'),
        'polarity': Vocab.load_vocab(args.vocab_dir + '/vocab_pol.vocab')
    }

    print(
        'token_vocab: {}, polarity_vocab:{}'.format(len(vocab['token']), len(vocab['polarity']))
    )

    args.tok_size = len(vocab['token'])
    return vocab


def load_one_data(args, file_name, vocab, tokenizer, block_shuffle=True, is_shuffle=True):
    print('Loading data from {} with batch size {}...'.format(file_name, args.batch_size))
    one_dataset = ABSA_Dataset(args, file_name, vocab, tokenizer)

    if block_shuffle and is_shuffle:
        one_dataloader = ABSA_DataLoader(one_dataset,
                                         sort_key=lambda x: x[args.sort_key_idx],
                                         is_shuffle=is_shuffle,
                                         batch_size=args.batch_size,
                                         collate_fn=ABSA_collate_fn
                                         )
    else:
        one_sampler = RandomSampler(one_dataset) if is_shuffle else SequentialSampler(one_dataset)

        one_dataloader = DataLoader(one_dataset,
                                    sampler=one_sampler,
                                    batch_size=args.batch_size,
                                    collate_fn=ABSA_collate_fn)
    return one_dataloader


def load_one_data_test(args, file_name, vocab, tokenizer, block_shuffle=True, is_shuffle=True):
    print('Loading data from {} with batch size {}...'.format(file_name, args.batch_size))
    one_dataset = ABSA_Dataset_test(args, file_name, vocab, tokenizer)

    if block_shuffle and is_shuffle:
        one_dataloader = ABSA_DataLoader(one_dataset,
                                         sort_key=lambda x: x[args.sort_key_idx],
                                         is_shuffle=is_shuffle,
                                         batch_size=args.batch_size,
                                         collate_fn=ABSA_collate_fn
                                         )
    else:
        one_sampler = RandomSampler(one_dataset) if is_shuffle else SequentialSampler(one_dataset)

        one_dataloader = DataLoader(one_dataset,
                                    sampler=one_sampler,
                                    batch_size=args.batch_size,
                                    collate_fn=ABSA_collate_fn)
    return one_dataloader


def load_data(args, vocab, tokenizer=None):
    if getattr(args, 'use_prompt_feature', False):
        import json as _json
        fields = set()
        for split, fname in (('train', getattr(args, 'train_file', 'train.json')),
                             ('valid', getattr(args, 'valid_file', 'valid.json')),
                             ('test', 'test.json')):
            path = '%s/%s' % (args.data_dir, fname)
            try:
                with open(path, encoding='utf-8') as f:
                    raw = _json.load(f)
            except FileNotFoundError:
                continue
            for d in raw:
                for a in d['aspects']:
                    for k in a:
                        if 'sentiment' in k.lower() and k != 'polarity' and k not in EXCLUDED_LLM_FIELDS:
                            fields.add(k)
        args.llm_field_names = sorted(fields)
        print('[llm-fields] %d sentiment fields: %s' % (len(fields), sorted(fields)))

    train_dataloader = load_one_data(args, file_name=args.data_dir + '/' + getattr(args, 'train_file', 'train.json'),
                                     vocab=vocab, tokenizer=tokenizer, is_shuffle=True)

    valid_dataloader = load_one_data(args, file_name=args.data_dir + '/' + getattr(args, 'valid_file', 'valid.json'),
                                     vocab=vocab, tokenizer=tokenizer, is_shuffle=False)

    test_dataloader = load_one_data(args, file_name=args.data_dir + '/' + getattr(args, 'test_file', 'test.json'),
                                    vocab=vocab, tokenizer=tokenizer, is_shuffle=False)

    return train_dataloader, valid_dataloader, test_dataloader
