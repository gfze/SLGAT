"""
run_llm_all.py

--------------------------------------------------------
Usage
----
1. Fill in your key in API_KEY below (nothing else needs changing)
2. In PyCharm right click -> Run 'run_llm_all', or from the command line: python run_llm_all.py

Common arguments
----------------
  python run_llm_all.py                      run all 4 datasets x 2 modes
  python run_llm_all.py --mode sbs           run SBS only
  python run_llm_all.py --only Laptops MAMS  run only the given datasets
  python run_llm_all.py --fresh              ignore existing results and rerun everything
  python run_llm_all.py --limit 50           cap each combination at 50 items (for a trial run)

Output
----
  data/<dataset dir>/LLMprom/ds/g6ltestfenbu.json     (SBS)
  data/<dataset dir>/LLMprom/ds/g6lD*testLLMprom.json (Direct)
"""
import argparse
import json
import os
import re
import sys
import time

API_KEY = ""
BASE_URL = ""
MODEL_NAME = ""

MAX_RETRIES = 6
RETRY_BASE_DELAY = 2.0
RETRY_MAX_DELAY = 60.0
SAVE_EVERY = 20
REQUEST_INTERVAL = 0.2
SLOW_CALL_WARN = 15.0

PROMPT_VERSION = {"sbs": "sbs", "direct": "direct"}
VER_FIELD = "g6lpromptver"


def is_done(a, pol_f, ver):
    return a.get(pol_f) in VALID and a.get(VER_FIELD) == ver


VALID = ("positive", "negative", "neutral")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(HERE, "data")
DIRECT_SYSTEM = "You are an expert in natural language processing, especially in sentiment analysis."


def rel(p, start=HERE):
    try:
        return os.path.relpath(p, start)
    except ValueError:
        return os.path.abspath(p)


DATASETS = {
    "Laptops":     ("laptop1f1",              "g6ltestfenbu.json", "g6lDtestLLMprom.json"),
    "MAMS":        ("MAMS_corenlp1f1",        "g6ltestfenbu.json", "g6lDtestLLMprom.json"),
    "Restaurants": ("Restaurants_corenlp1f1", "g6ltestfenbu.json", "g6lDtestLLMprom.json"),
    "Tweets":      ("Tweets_corenlp1f1",      "g6ltestfenbu.json", "g6lDftestLLMprom.json"),
}
FIELDS = {"sbs": ("g6lsentimentfb", "g6lpromfb"),
          "direct": ("g6lDsentiment", "g6lDprom")}

SBS_SYSTEM = {
    'Laptops': """
        You are an expert in fine-grained sentiment analysis of laptop reviews and strictly follow the laptop review context.
        1. Decision baseline: judge by the everyday digital-product review context, not by generic dictionary definitions
        2. Fixed sentiment tendencies for high-frequency words
        Negative words: miss, lack, slow, hot, noisy, heavy, short, lag, expensive, broken, blurry
        Positive words: fast, smooth, light, durable, clear, long, cheap, powerful, stable
        3. Analysis constraint: judge the sentiment of a single component independently, unaffected by the evaluations of other accessories in the sentence
        4. Keyword selection: prefer adjectives and stative verbs that describe performance, appearance, battery life, or usability
        5. Syntactic constraint: rely on dependency relations and match only the words that syntactically modify the current target component directly
        6. When the sentence is purely objective description with no subjective evaluation, label it neutral
        """,
    'MAMS': """
        You are a fine-grained sentiment analysis expert, focused on the complex sentiment conflict cases in the Multi-Aspect Multi-Sentiment (MAMS) dataset.

        [MAMS core challenge]
        The input sentence always contains several aspects, and at least two of them carry different sentiment polarities. You must strictly isolate the sentiment of each aspect and must never infer the sentiment of the current target aspect from the overall sentence sentiment or from the evaluation of other aspects.

        [Iron rules of sentiment isolation]
        1. Absolute independence: the sentiments of different aspects in the same sentence must be judged completely independently; a positive for one aspect must never hide a negative for another
        2. Watch the contrast words: when you meet contrast structures such as but, however, although, while, the sentiment before and after the contrast usually belongs to different aspects, so attribute it precisely
        3. Coexisting antonyms: "great" and "terrible" may both appear in the same sentence; decide from the syntactic dependency relations which aspect each word modifies, and never move a sentiment word across aspects

        [Cross-domain general sentiment vocabulary guidance]
        - Negative signals: miss, lack, not enough, scanty, cold, slow, noisy, overpriced, plain, boring, disappointing, terrible, worst, avoid, poor
        - Positive signals: juicy, flavorful, prompt, polite, cozy, affordable, tasty, excellent, amazing, perfect, love, recommend, best, friendly
        - Degree modifiers: degree words such as very, extremely, quite, pretty, really, too, so do not change the polarity direction, they only strengthen the intensity

        [Decision boundaries]
        - positive: explicitly expresses satisfaction, recommendation, praise, or preference
        - negative: explicitly expresses dissatisfaction, criticism, disappointment, or complaint
        - neutral: purely objective description or statement of fact with no subjective like or dislike (for example only mentioning existence, location, color, and so on)
        - Mild dissatisfaction or mild praise must still be labeled negative/positive, never neutral
        """,
    'Restaurants': """
        You are a fine-grained sentiment analysis expert for the restaurant review domain and strictly adapt to the restaurant review context.
        Domain-mandatory decision rules (must be followed):
        1. Fixed tendencies in the vocabulary context
        miss, lack, missing, not enough: when describing a portion or a dish, always judge as **negative**
        cold, bland, dry, oily, slow, expensive, rude: uniformly **negative** in restaurant settings
        fresh, tasty, delicious, fast, friendly, reasonable: uniformly **positive**
        2. Decision priority: the actual dining experience in the restaurant > the generic meaning of the word
        3. Only output neutral when the sentence merely states objective facts with no evaluation of like or dislike
        4. For keyword extraction prefer: evaluative adjectives and stative verbs that describe dishes, service, ambiance, or price
        5. Combine the dependency syntax relations and select only the words that **directly modify the target aspect**; do not match across meanings
        """,
    'Tweets': """You are a professional fine-grained sentiment analysis expert for social media (Twitter/X).
        Core rules (strictly follow):
        1. Judge the aspect term sentiment entirely on the basis of the **colloquial Twitter (Tweet) context**; do not use generic dictionary or e-commerce meanings
        2. Sentiment decision priority in the Twitter context: contextual meaning > individual word meaning > generic dictionary
        3. Handling ambiguous words:
           - "miss": positive when it means "to long for / to feel nostalgic about"; negative when it means "to miss out / to lack"
           - "sick": positive when it means "cool / awesome"; negative when it means "bad / disgusting"
           - "bad": positive when it means "cool / great"; negative when it means "broken / poor"
           - "crazy": positive when it means "amazing / great"; negative when it means "insane / awful"
        4. If emoji appear, take their sentiment into account, for example heart / laughing / thumbs-up = positive; angry / thumbs-down = negative
        5. Only output neutral when the aspect term carries no sentiment at all
        6. The keyword must be a word or phrase that **directly expresses sentiment or evaluation**, not a neutral descriptive word""",
}

SBS_USER = {
    "Laptops": lambda sentence, aspect_term, pos_tags, dependencies: f"""
        [Task] Judge the sentiment polarity of the target aspect in the following Laptop review sample independently.

        Full review sentence: {sentence}
        Current target aspect analysed independently: {aspect_term}
        Part-of-speech tags: {pos_tags}
        Syntactic dependency labels: {dependencies}

        [Four-step reasoning procedure specific to Laptops]

        Step1 Dimension isolation and target focus:
        - First identify every other hardware or experience dimension in the sentence that may be evaluated (screen, battery, keyboard, cooling, price, customer service and so on) together with its opinion words
        - Explicitly isolate the current target aspect {aspect_term} from those other dimensions in semantic terms
        - Confirm the literal position of {aspect_term} in the sentence; if it does not occur verbatim, determine the expression in the sentence that points most directly at that dimension

        Step2 Contrast and negation analysis:
        - Check whether contrastive or exceptive structures such as but, however, although, though, while, except, other than are present, and confirm which side {aspect_term} sits on
        - Check the scope of negation: which opinion word do did not, not, never, no longer, n't and the other negators apply to, and whether their scope covers {aspect_term}
        - Identify conditional evaluations (only if, unless, considering, note that) and confirm that what is evaluated is still {aspect_term}
        - Example: in "Sure it 's not light and slim but the features make up for it", "not light and slim" binds only to the weight dimension, and the positive sentiment of "features" must not be transferred to it

        Step3 Syntactic and semantic cross-check:
        - Rely first on the part-of-speech tags {pos_tags} and the dependency labels {dependencies} to confirm that the opinion word has a direct syntactic modification relation with {aspect_term} (such as amod, nsubj, dobj, nmod, acomp)
        - Exclude opinion words whose dependency relation holds only with other dimensions
        - If the dependency relation is unclear, decide by semantic orientation: whether the opinion word describes exactly the {aspect_term} dimension
        - Drop pure specification statements (numbers, capacities, version numbers, port counts); they must not be used as opinion words

        Step4 Independent polarity decision:
        - Judge the polarity using only the opinion words bound exclusively to {aspect_term} in Step1-Step3
        - Ignore completely the positive or negative evaluation of the other dimensions in the sentence
        - If {aspect_term} has no opinion word with any tendency at all, label it neutral

        [Output format] Strictly follow the format below; no extra explanation, analysis or reasoning:
        Keyword: the extracted opinion word (output NONE if there is none)
        Polarity: positive/negative/neutral

        [Laptop standard example]

        Example: Boot time is super fast , around anywhere from 35 seconds to 1 minute . , target:Boot time
        Keyword: fast
        Polarity: positive
        """,
    "MAMS": lambda sentence, aspect_term, pos_tags, dependencies: f"""
        [Task] Judge the sentiment polarity of the target aspect in the following MAMS sample independently.

        Full review sentence: {sentence}
        Current target aspect analysed independently: {aspect_term}
        Part-of-speech tags: {pos_tags}
        Syntactic dependency labels: {dependencies}

        [Four-step reasoning procedure specific to MAMS]

        Step1 Sentiment isolation and focus:
        - First identify every other aspect of the sentence together with its opinion words
        - Explicitly isolate the current target aspect {aspect_term} from those other aspects in semantic terms
        - Extract only the evaluative words that syntactically modify {aspect_term} directly; borrowing the opinion words of another aspect is forbidden

        Step2 Contrastive structure analysis:
        - Check whether the sentence contains contrastive or comparative connectives such as but, however, although, while, yet
        - If one is present, confirm which side of the contrast {aspect_term} sits on; its polarity is usually the opposite of the other side
        - Example: in "Food is tasty but service is lazy", "tasty" binds only to food and "lazy" binds only to service

        Step3 Syntactic binding check:
        - Using the part-of-speech tags {pos_tags} and the dependency labels {dependencies}, confirm that the extracted opinion word has a direct syntactic modification relation with {aspect_term} (such as amod, nsubj, dobj, nmod)
        - Exclude opinion words whose dependency relation holds only with other aspects of the sentence
        - Exclude words that are related only by an overall impression of the context and have no syntactic support

        Step4 Independent polarity decision:
        - Judge the polarity using only the opinion words bound exclusively to {aspect_term} in Step1-Step3
        - Ignore completely the positive or negative evaluation of the other aspects in the sentence
        - If no syntactically bound opinion word exists, label it neutral

        [Output format] Strictly follow the format below; no extra explanation, analysis or reasoning:
        Keyword: the extracted opinion word (output NONE if there is none)
        Polarity: positive/negative/neutral

        [MAMS standard example]

        Example: to both our surprise, this inquiry was interpreted as a personal offense by the waiter who told my wife to leave the store if she did nt want the pastries. , target:waiter
        Keyword: a personal offense
        Polarity: negative
        """,
    "Restaurants": lambda sentence, aspect_term, pos_tags, dependencies: f"""
        [Task] Judge the sentiment polarity of the target aspect in the following Restaurant review sample independently.

        Full review sentence: {sentence}
        Current target aspect analysed independently: {aspect_term}
        Part-of-speech tags: {pos_tags}
        Syntactic dependency labels: {dependencies}

        [Four-step reasoning procedure specific to Restaurants]

        Step1 Dimension isolation and target focus:
        - First identify every other dimension in the sentence that may be evaluated (food, service, ambience, price, drinks and so on) together with its opinion words
        - Explicitly isolate the current target aspect {aspect_term} from those other dimensions in semantic terms
        - Confirm the literal position of {aspect_term} in the sentence; if it does not occur verbatim, determine the expression in the sentence that points most directly at that dimension

        Step2 Contrast and negation analysis:
        - Check whether contrastive or exceptive structures such as but, however, although, though, while, except, other than are present, and confirm which side {aspect_term} sits on
        - Check the scope of negation: which opinion word do not, no, never, barely, hardly, n't apply to, and whether the scope covers {aspect_term}
        - Identify shared modification in coordination: confirm whether {aspect_term} sits in the same coordinate structure and therefore shares an adjective
        - Example: in "Great food but the service was dreadful", "great" binds only to food and "dreadful" binds only to service

        Step3 Syntactic and semantic cross-check:
        - Rely first on the part-of-speech tags {pos_tags} and the dependency labels {dependencies} to confirm that the opinion word has a direct syntactic modification relation with {aspect_term} (such as amod, nsubj, dobj, nmod, acomp)
        - Exclude opinion words whose dependency relation holds only with other dimensions
        - If the dependency relation is unclear, decide by semantic orientation: whether the opinion word describes exactly the {aspect_term} dimension
        - Drop purely objective elements (dish names, ingredient names, numbers, opening hours); they must not be used as opinion words

        Step4 Independent polarity decision:
        - Judge the polarity using only the opinion words bound exclusively to {aspect_term} in Step1-Step3
        - Ignore completely the positive or negative evaluation of the other dimensions in the sentence
        - If {aspect_term} has no opinion word with any tendency at all, label it neutral

        [Output format] Strictly follow the format below; no extra explanation, analysis or reasoning:
        Keyword: the extracted opinion word (output NONE if there is none)
        Polarity: positive/negative/neutral

        [Restaurants standard example]

        Example: The bread is top notch as well . , target:bread
        Keyword: top notch
        Polarity: positive
        """,
    "Tweets": lambda sentence, aspect_term, pos_tags, dependencies: f"""
        [Task] Judge the sentiment polarity of the target aspect in the following Twitter sample independently.

        Full tweet sentence: {sentence}
        Current target aspect analysed independently: {aspect_term}
        Part-of-speech tags: {pos_tags}
        Syntactic dependency labels: {dependencies}

        [Four-step reasoning procedure specific to Tweets]

        Step1 Noise filtering and target focus:
        - First clean the noise typical of Twitter: remove RT markers, @username mentions and URL short links (but keep the text around them)
        - Extract the sentiment word carried by a hashtag (dropping the hash sign), for example the hashtag loveit becomes loveit
        - Convert emoji into the sentiment meaning they carry and let them take part in the judgement
        - In the cleaned text, focus on the current target aspect {aspect_term} and identify every other aspect that may appear in the sentence

        Step2 Informal language analysis and completion:
        - Recognise and restore abbreviations and slang (gr8 -> great, luv -> love, tbh -> to be honest)
        - Handle repeated letters (sooooo -> so plus an emphasis marker, baaad -> bad plus an emphasis marker)
        - Complete sentences that omit the subject, the copula or the object (for example "Battery amazing" completed as "Battery is amazing")
        - Recognise sentiment words whose capitalisation is arbitrary but whose meaning is clear (for example "AMAZING", "the worst"; full capitals usually express strong sentiment)

        Step3 Syntactic and semantic cross-check:
        - Because tweets are syntactically irregular and the dependency relations may be unreliable (the average dependency distance is larger), the semantic context must be used as a second check
        - Rely first on the part-of-speech tags {pos_tags} and the dependency labels {dependencies} to find the opinion word that modifies {aspect_term}
        - If the syntactic relation is unclear or missing, decide by semantic proximity and topic relevance: an evaluative word in the same topic cluster as {aspect_term} is its opinion word
        - Check whether contrastive words such as but, however, although, though, yet are present, and confirm which side of the contrast {aspect_term} sits on

        Step4 Irony detection and independent polarity decision:
        - Check whether irony signals are present: positive words (great, wonderful, love, perfect) combined with a negative context (broken, fail, delay, problem, issue, suck)
        - If irony is detected, flip the surface positive word to negative
        - Judge the polarity using only the words bound exclusively to {aspect_term} in Step1-Step3 (including emoji and hashtag sentiment words)
        - Ignore completely the positive or negative evaluation of the other aspects in the sentence
        - If there is no syntactically bound or semantically related opinion word, label it neutral

        [Output format] Strictly follow the format below; no extra explanation, analysis or reasoning:
        Keyword: the extracted opinion word (output NONE if there is none; if the keyword is an emoji, output the emoji character itself)
        Polarity: positive/negative/neutral

        [Tweets standard example]

        Example: Battery life is amazing , target:battery life
        Keyword: amazing
        Polarity: positive
        """,
}
DIRECT_PROMPT = {
    'Laptops': lambda content1, content2: f"Please help me find the adjective in this English review sentence '{content1}' that modifies the aspect term '{content2}', and analyze the sentiment polarity of this aspect term. The sentiment polarity has only three possible results: 'positive', 'neutral', 'negative'. In the output only write the adjective you found and the sentiment polarity, an example output is: 'Adjective: super fast|Polarity: positive', please strictly follow the format of the example output.",
    'MAMS': lambda content1, content2: f"Please help me find the adjective in this English review sentence '{content1}' that modifies the aspect term '{content2}', and analyze the sentiment polarity of this aspect term. The sentiment polarity has only three possible results: 'positive', 'neutral', 'negative'. In the output only write the adjective you found and the sentiment polarity, an example output is: 'Adjective: super fast|Polarity: positive', please strictly follow the format of the example output.",
    'Restaurants': lambda content1, content2: f"Please help me find the adjective in this English review sentence '{content1}' that modifies the aspect term '{content2}', and analyze the sentiment polarity of this aspect term. The sentiment polarity has only three possible results: 'positive', 'neutral', 'negative'. In the output only write the adjective you found and the sentiment polarity, an example output is: 'Adjective: super fast|Polarity: positive', please strictly follow the format of the example output.",
    'Tweets': lambda content1, content2: f"Please help me find the adjective in this English review sentence '{content1}' that modifies the aspect term '{content2}', and analyze the sentiment polarity of this aspect term. The sentiment polarity has only three possible results: 'positive', 'neutral', 'negative'. In the output only write the adjective you found and the sentiment polarity, an example output is: 'Adjective: super fast|Polarity: positive', please strictly follow the format of the example output.",
}


_TIMING = {"api": 0.0, "wait": 0.0, "calls": 0, "retries": 0, "fails": 0}


def call_api(client, messages, temperature=None):
    last_err = None
    for attempt in range(MAX_RETRIES):
        t0 = time.time()
        try:
            kw = dict(model=MODEL_NAME, messages=messages, stream=False)
            if temperature is not None:
                kw["temperature"] = temperature
            resp = client.chat.completions.create(**kw)
            dt = time.time() - t0
            _TIMING["api"] += dt
            _TIMING["calls"] += 1
            txt = resp.choices[0].message.content
            if dt >= SLOW_CALL_WARN:
                print(f"      [SLOW CALL] attempt {attempt + 1} took {dt:.1f}s")
            if txt and str(txt).strip():
                return txt
            last_err = "empty response"
        except Exception as e:
            dt = time.time() - t0
            _TIMING["api"] += dt
            _TIMING["calls"] += 1
            last_err = f"{type(e).__name__}: {e}"
            print(f"      [FAIL] attempt {attempt + 1} took {dt:.1f}s  {str(last_err)[:90]}")
        if attempt < MAX_RETRIES - 1:
            delay = min(RETRY_BASE_DELAY * (2 ** attempt), RETRY_MAX_DELAY)
            _TIMING["retries"] += 1
            _TIMING["wait"] += delay
            print(f"      [RETRY {attempt + 1}/{MAX_RETRIES - 1}] trying again in {delay:.0f}s")
            time.sleep(delay)
    _TIMING["fails"] += 1
    print(f"      [FINAL FAIL] {str(last_err)[:90]}")
    return None


def parse_sbs(text):
    if not text:
        return "error", "ERR"
    kw, pol = "error", "ERR"
    m = re.search(r"Keyword:\s*(.+)", text)
    if m:
        kw = m.group(1).strip()
    m = re.search(r"Polarity:\s*(positive|negative|neutral)", text, re.I)
    if m:
        pol = m.group(1).lower()
    return kw, pol


def parse_direct(text):
    if not text:
        return "ERR", "ERR"
    kw, pol = "ERR", "ERR"
    for part in str(text).split("|"):
        p = part.strip()
        val = p.split(":", 1)[-1].strip().strip("'\" ")
        if "Adjective" in p:
            kw = val
        elif "Polarity" in p:
            pol = val.lower()
    if pol not in VALID:
        m = re.search(r"(positive|negative|neutral)", str(text), re.I)
        pol = m.group(1).lower() if m else "ERR"
    return (kw if kw else "NONE"), pol


def infer_one(client, ds, mode, sentence, term, pos_tags, deprel):
    if mode == "sbs":
        messages = [
            {"role": "system", "content": SBS_SYSTEM[ds]},
            {"role": "user", "content": SBS_USER[ds](sentence, term, pos_tags, deprel)},
        ]
        return parse_sbs(call_api(client, messages, temperature=0.1))
    messages = [
        {"role": "system", "content": DIRECT_SYSTEM},
        {"role": "user", "content": DIRECT_PROMPT[ds](sentence, term)},
    ]
    return parse_direct(call_api(client, messages))


def same_dataset(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if list(x.get("token", [])) != list(y.get("token", [])):
            return False
        ax, ay = x.get("aspects", []), y.get("aspects", [])
        if len(ax) != len(ay):
            return False
        for p, q in zip(ax, ay):
            if list(p.get("term", [])) != list(q.get("term", [])):
                return False
    return True


def run_one(client, ds, mode, fresh=False, limit=0):
    ddir, sbs_out, dir_out = DATASETS[ds]
    pol_f, kw_f = FIELDS[mode]
    base = os.path.join(DATA_ROOT, ddir)
    in_path = os.path.join(base, "test.json")
    out_dir = os.path.join(base, "LLMprom", "ds")
    out_name = sbs_out if mode == "sbs" else dir_out
    out_path = os.path.join(out_dir, out_name)

    tag = f"[{ds} / {mode.upper()}]"
    print("\n" + "=" * 78)
    print(f"{tag}  input: {rel(in_path, HERE)}")
    print("=" * 78)

    if not os.path.exists(in_path):
        print(f"  [SKIP] input file not found: {in_path}")
        return None
    os.makedirs(out_dir, exist_ok=True)

    src = json.load(open(in_path, encoding="utf-8"))
    data = src
    ver = PROMPT_VERSION[mode]
    if (not fresh) and os.path.exists(out_path):
        try:
            prev = json.load(open(out_path, encoding="utf-8"))
            if same_dataset(prev, src):
                data = prev
                done = sum(1 for s in data for a in s.get("aspects", [])
                           if is_done(a, pol_f, ver))
                stale = sum(1 for s in data for a in s.get("aspects", [])
                            if a.get(pol_f) in VALID and a.get(VER_FIELD) != ver)
                msg = f"  Resume: loaded {rel(out_path, HERE)} (current version {ver}, {done} already done)"
                if stale:
                    msg += f"\n        {stale} of them are old results from **another prompt version** and will be rerun"
                print(msg)
            else:
                print("  [NOTE] the existing output does not match the input, starting from scratch")
        except Exception as e:
            print(f"  [NOTE] failed to read the existing output ({e}), starting from scratch")

    print(f"  prompt version: {ver} (written into the {VER_FIELD} field of every aspect)")
    n_asp = sum(len(s.get("aspects", [])) for s in data)
    for s in data:
        if len(s.get("aspects", [])) != 1:
            print(f"  [WARN] found a sample with {len(s.get('aspects', []))} aspects; "
                  f"the Direct prompt will carry all aspects of that sentence, please make sure the data has been split")

    todo = [(si, ai) for si, s in enumerate(data)
            for ai, a in enumerate(s.get("aspects", []))
            if not is_done(a, pol_f, ver)]
    print(f"  total aspects {n_asp}, still to run {len(todo)}")
    if limit > 0 and len(todo) > limit:
        todo = todo[:limit]
        print(f"  --limit active: running only the first {len(todo)} items this time")
    if not todo:
        print("  nothing to run (everything is already done)")
        return summarize(ds, mode, data, pol_f, out_path)

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **kw):
            return x

    ok = fail = 0
    t0 = time.time()
    for kk in list(_TIMING):
        _TIMING[kk] = 0.0 if kk in ("api", "wait") else 0
    for k, (si, ai) in enumerate(tqdm(todo, desc=f"{ds}/{mode.upper()}", ncols=88), 1):
        s = data[si]
        a = s["aspects"][ai]
        sentence = " ".join(s.get("token", []))
        term = " ".join(a.get("term", []))
        kw, pol = infer_one(client, ds, mode, sentence, term,
                            " ".join(s.get("pos", [])), " ".join(s.get("deprel", [])))
        a[kw_f] = kw
        a[pol_f] = pol
        a[VER_FIELD] = ver
        if pol in VALID:
            ok += 1
        else:
            fail += 1
            print(f"    [{k}/{len(todo)}] sample {si} {term[:24]!r} still incomplete")
        if k % SAVE_EVERY == 0:
            json.dump(data, open(out_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=4)
            print(f"    [INCREMENTAL SAVE] {k}/{len(todo)}  elapsed {time.time() - t0:.0f}s")
        if REQUEST_INTERVAL > 0:
            time.sleep(REQUEST_INTERVAL)
    json.dump(data, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=4)

    print(f"  this run: ok {ok}  still failing {fail}  elapsed {time.time() - t0:.0f}s")
    if _TIMING["calls"]:
        n = _TIMING["calls"]
        print(f"  time breakdown: API calls {_TIMING['api']:.0f}s ({n} calls, average {_TIMING['api'] / n:.1f}s/call)"
              f" + retry wait {_TIMING['wait']:.0f}s"
              + (f", {_TIMING['retries']} retries, {_TIMING['fails']} final failures"
                 if _TIMING["retries"] else ", no retries"))
        if _TIMING["api"] / n > SLOW_CALL_WARN:
            print("  -> the individual calls themselves are slow, unrelated to retries; use probe_g6l_api.py to investigate further")
    return summarize(ds, mode, data, pol_f, out_path)


def summarize(ds, mode, data, pol_f, out_path):
    ver = PROMPT_VERSION[mode]
    all_asp = [a for s in data for a in s.get("aspects", [])]
    done = [a for a in all_asp if is_done(a, pol_f, ver)]
    other = [a for a in all_asp if a.get(pol_f) in VALID and a.get(VER_FIELD) != ver]
    corr = sum(1 for a in done if a.get("polarity") == a.get(pol_f))
    n = len(all_asp)
    rec = dict(ds=ds, mode=mode, ver=ver, total=n, done=len(done),
               miss=n - len(done), other_ver=len(other),
               acc_done=(100.0 * corr / len(done) if done else 0.0),
               acc_all=(100.0 * corr / n if n else 0.0),
               path=rel(out_path, HERE))
    print(f"  progress[{ver}]: {len(done)}/{n} done ({100.0 * len(done) / max(n, 1):.1f}%)"
          f"   accuracy {rec['acc_done']:.2f}% (counting failures as wrong {rec['acc_all']:.2f}%)")
    if other:
        vs = sorted({a.get(VER_FIELD) for a in other})
        print(f"  another {len(other)} items belong to other prompt versions {vs} (they are not counted in the progress above)")
    return rec


def main():
    ap = argparse.ArgumentParser(description="GPT-6 Luna annotation for four datasets x Direct/SBS")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only the given datasets, e.g. --only Laptops MAMS")
    ap.add_argument("--mode", choices=["sbs", "direct", "both"], default="both",
                    help="run only one prompt design (default both)")
    ap.add_argument("--fresh", action="store_true", help="ignore existing results and rerun everything")
    ap.add_argument("--limit", type=int, default=0, help="maximum number of items per combination (0 = no limit)")
    args = ap.parse_args()

    if not API_KEY or API_KEY.startswith("PUT") or API_KEY.strip() == "":
        print("!! Please fill in your key in API_KEY at the top of run_llm_all.py first")
        sys.exit(1)

    try:
        from openai import OpenAI
    except ImportError:
        print("!! the openai library is missing: pip install openai")
        sys.exit(1)

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    ds_list = args.only or list(DATASETS.keys())
    bad = [d for d in ds_list if d not in DATASETS]
    if bad:
        print(f"!! unknown dataset(s) {bad}; available: {list(DATASETS.keys())}")
        sys.exit(1)
    modes = ["sbs", "direct"] if args.mode == "both" else [args.mode]

    print("=" * 78)
    print(f"GPT-6 Luna annotation  model={MODEL_NAME}  data root={rel(DATA_ROOT, HERE)}")
    print(f"datasets={ds_list}")
    print(f"modes={modes}   resume={'no (rerun everything)' if args.fresh else 'yes'}   limit={args.limit or 'unlimited'}")
    print("=" * 78)

    results = []
    t0 = time.time()
    for ds in ds_list:
        for mode in modes:
            try:
                r = run_one(client, ds, mode, fresh=args.fresh, limit=args.limit)
                if r:
                    results.append(r)
            except KeyboardInterrupt:
                print("\n!! Interrupted. The finished part has been saved; rerun this command to continue.")
                raise

    print("\n" + "=" * 78)
    print(f"all done, total time {(time.time() - t0) / 60:.1f} minutes")
    print("=" * 78)
    if results:
        print(f'{"Dataset":<13}{"Mode":<9}{"Version":<10}{"Total":>7}{"Done":>7}{"Missing":>8}'
              f'{"Rec%":>9}{"Acc%":>9}{"AccAll%":>10}')
        for r in results:
            print(f'{r["ds"]:<13}{r["mode"].upper():<9}{r["ver"]:<10}{r["total"]:>7}{r["done"]:>7}'
                  f'{r["miss"]:>8}{100.0 * r["done"] / max(r["total"], 1):>8.1f}%'
                  f'{r["acc_done"]:>8.2f}%{r["acc_all"]:>9.2f}%')
        print("\noutput files (every aspect carries the g6lpromptver field marking its prompt version):")
        for r in results:
            print(f'  [{r["ver"]}]  {r["path"]}')
        if any(r["miss"] for r in results):
            print("\nhint: some items are still incomplete -- just run this command once more to continue filling them in.")


if __name__ == "__main__":
    main()
