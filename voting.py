import re
import asg
from collections import Counter
from collections import deque


def clean_sentiment(sent):
    if not sent or not isinstance(sent, str):
        return None
    sent = sent.strip().strip("'\"").lower()
    if sent in ('positive', 'negative', 'neutral'):
        return sent
    if 'pos' in sent: return 'positive'
    if 'neg' in sent: return 'negative'
    if 'neu' in sent: return 'neutral'
    if sent == 'err': return None
    return None


def extract_sentiments(aspect_dict):
    sentiments = []
    for key, value in aspect_dict.items():
        if 'sentiment' in key.lower() and key != 'polarity':
            cleaned = clean_sentiment(value)
            if cleaned:
                sentiments.append(cleaned)
    return sentiments


def vote_simple_majority(aspect_dict):
    sentiments = extract_sentiments(aspect_dict)
    if not sentiments:
        return None

    counter = Counter(sentiments)
    return counter.most_common(1)[0][0]


def vote_weighted(aspect_dict, variety, model_weights=None):
    # The weight of each LLM field should be the accuracy of the preliminary analysis
    # that the corresponding LLM gives on the test set, so that an LLM whose prior is
    # more accurate contributes more to the vote.
    if model_weights is None:
        model_weights = {
            'dsv4fsentimentfb': 1.0,
            'special': 0
        }

    scores = {'positive': 0, 'negative': 0, 'neutral': 0}

    for key, value in aspect_dict.items():
        if 'sentiment' in key.lower() and key != 'polarity':
            cleaned = clean_sentiment(value)
            if cleaned:
                weight = model_weights.get(key.lower(), 0.0)
                if weight > 0:
                    scores[cleaned] += weight

    if not any(scores.values()):
        only = clean_sentiment(aspect_dict.get('dsv4fsentimentfb'))
        return only if only else 'neutral'

    return max(scores, key=scores.get)


def vote_with_syntax_filter(aspect_dict, related_tokens, tokens):
    scores = {'positive': 0, 'negative': 0, 'neutral': 0}

    for key, value in aspect_dict.items():
        if 'sentiment' in key.lower() and key != 'polarity':
            cleaned = clean_sentiment(value)
            if not cleaned:
                continue

            prom_key = key.replace('sentiment', 'prom')
            prom_value = aspect_dict.get(prom_key, '')

            prom_relevant = False
            if prom_value and prom_value.upper() != 'NONE':
                prom_words = re.findall(r'\w+', prom_value.lower())
                for i, token in enumerate(tokens):
                    if token.lower() in prom_words and i in related_tokens:
                        prom_relevant = True
                        break

            if prom_relevant:
                scores[cleaned] += 1

    if sum(scores.values()) == 0:
        return vote_simple_majority(aspect_dict)

    return max(scores, key=scores.get)

def rule1_consistency(tokens, predicted, keywords):
    if not keywords or keywords.strip() == 'NONE':
        return False
    keyword_list = re.findall(r'\b[a-zA-Z]+\b', keywords.lower())
    if not keyword_list:
        return False
    has_pos = any(w in POSITIVE_WORDS for w in keyword_list)
    has_neg = any(w in NEGATIVE_WORDS for w in keyword_list)
    if has_pos and has_neg:
        return False
    if has_pos and predicted != 'positive':
        return False
    if has_neg and predicted != 'negative':
        return False
    if not has_pos and not has_neg and predicted != 'neutral':
        return False
    return True

def rule2_complexity(tokens):
    sentence = ' '.join(tokens).lower()
    if re.search(r'\b(but|although|though|however|yet)\b', sentence):
        return True
    if re.search(r'\bif\b', sentence):
        return True
    return False

def rule3_dependency_distance(tokens, head, aspect_start, aspect_end, keywords):
    if not keywords or keywords.strip() == 'NONE':
        return True
    keyword_list = re.findall(r'\b[a-zA-Z]+\b', keywords.lower())
    if not keyword_list:
        return True
    keyword_idx = None
    for i, token in enumerate(tokens):
        if token.lower() in keyword_list:
            keyword_idx = i
            break
    if keyword_idx is None:
        return True
    n = len(tokens)
    adj = [[] for _ in range(n)]
    for i, parent in enumerate(head):
        if parent != i:
            adj[i].append(parent)
            adj[parent].append(i)
    target_center = (aspect_start + aspect_end - 1) // 2
    visited = [False]*n
    queue = deque([(keyword_idx, 0)])
    visited[keyword_idx] = True
    while queue:
        node, dist = queue.popleft()
        if node == target_center:
            return dist > 3
        for nb in adj[node]:
            if not visited[nb]:
                visited[nb] = True
                queue.append((nb, dist+1))
    return True

def choose_word(sample, variety):

    POSITIVE_WORDS = {'love', 'like', 'good', 'great', 'amazing', 'awesome', 'best', 'nice', 'cool', 'fantastic', 'loved', 'enjoy'}
    NEGATIVE_WORDS = {'hate', 'bad', 'worst', 'sucks', 'suck', 'awful', 'terrible', 'horrible', 'stupid', 'boring', 'disappointed'}

    tokens = sample.get('token', [])
    head = sample.get('head', [])
    aspects = sample.get('aspects', [])
    predicted = sample.get('dsv4fsentimentfb', 'neutral')
    keywords = sample.get('dsv4fpromfb', 'NONE')

    if not aspects or not tokens or not head:
        return 'UNKNOWN'

    aspect = aspects[0]
    from_idx = aspect.get('from', 0)
    to_idx = aspect.get('to', 0)

    if to_idx - from_idx > 3:
        return 'UNKNOWN'

    if rule2_complexity(tokens):
        return 'UNKNOWN'

    if not rule1_consistency(tokens, predicted, keywords):
        return 'UNKNOWN'

    if rule3_dependency_distance(tokens, head, from_idx, to_idx, keywords):
        return 'UNKNOWN'

    return predicted

def choose_wordps(sample, variety):
    import re
    from collections import deque

    polarity = sample.get('polarity')
    predicted = sample.get('dsv4fsentimentfb')

    if predicted == polarity:
        return predicted
    elif predicted != polarity:
        return variety

def ensemble_predict(aspect_dict, tokens=None, related_tokens=None, method='weighted', variety=None):
    if method == 'simple':
        return vote_simple_majority(aspect_dict)
    elif method == 'weighted':
        return vote_weighted(aspect_dict, variety)
    elif method == 'syntax_filtered':
        if related_tokens is None:
            related_tokens = set(range(len(tokens)))
        return vote_with_syntax_filter(aspect_dict, related_tokens, tokens)
    else:
        raise ValueError(f"Unknown method: {method}")


def smart_ensemble(aspect_dict, tokens, related_tokens, variety=None):
    filtered_result = vote_with_syntax_filter(aspect_dict, related_tokens, tokens)

    sentiments = extract_sentiments(aspect_dict)
    if len(sentiments) < 2:
        return vote_weighted(aspect_dict, variety)

    return filtered_result

if __name__ == "__main__":
    aspect = {
        "term": ["installation", "disk", "(", "DVD"],
        "polarity": "neutral",
        "dssentiment": "negative",
        "g5sentiment": "negative",
        "ge31sentiment": "negative",
        "dsv4sentiment": "negative",
        "gpt55sentimentfb1": "negative",
        "dsv4sentimentfb": "negative",
        "dsv4sentimentfb2": "neutral",
        "gpt55sentimentfb2": "negative",
        "gpt54sentimentfb1": "negative"
    }

    result1 = vote_simple_majority(aspect)
    print(f"simple majority vote: {result1}")

    result2 = vote_weighted(aspect, 'Laptops')
    print(f"weighted vote: {result2}")

    tokens = ["installation", "disk", "(", "DVD", "is", "not", "included"]
    related_tokens = {0, 1, 3}
    result3 = vote_with_syntax_filter(aspect, related_tokens, tokens)
    print(f"syntax filtered vote: {result3}")


    tokens = ["installation", "disk", "(", "DVD", "is", "not", "included"]
    related_tokens = {0, 1, 3}
    result3 = smart_ensemble(aspect, related_tokens, tokens)
    print(f"vote: {result3}")
