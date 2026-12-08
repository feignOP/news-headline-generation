"""Prompt building and few-shot example selection for the E0 prompting study."""

import numpy as np

from shared.data import EXAMPLE_TRUNC_TOKENS, MAX_PROMPT_TOKENS, MAX_SRC_TOKENS, TRAIN_PROMPT

INSTRUCTIONS = {
    "headline": "Write a headline for this news article.",
    "summarize": "summarize:",
}

SETTINGS = ["k0_headline", "k0_summarize",
            "k1_random", "k1_tfidf", "k3_random", "k3_tfidf", "k5_random", "k5_tfidf"]


def parse_setting(name):
    k, rest = name.split("_", 1)
    k = int(k[1:])
    if k == 0:
        return {"k": 0, "instruction": rest, "choice": None}
    return {"k": k, "instruction": "headline", "choice": rest}


def n_tokens(tok, text):
    return len(tok(text, add_special_tokens=False).input_ids)


def truncate_tokens(tok, text, n):
    ids = tok(text, add_special_tokens=False).input_ids
    if len(ids) <= n:
        return text
    return tok.decode(ids[:n], skip_special_tokens=True)


def train_prompt(content):
    """Prompt for the trained models (E1 to E3); the tokenizer cuts it at 512 tokens."""
    return TRAIN_PROMPT.format(content=content)


def build_prompt(tok, instruction, article, examples=()):
    """
    k = 0, 'summarize': 'summarize: {article}'.
    Otherwise the Article/Headline format of the plan, examples first, target last.
    The target article is cut to 512 tokens first so 'Headline:' is never truncated away.
    If the prompt is over 1,024 tokens, every example article is cut to 150 tokens.
    """
    article = truncate_tokens(tok, article, MAX_SRC_TOKENS)
    if instruction == "summarize":
        return f"summarize: {article}"

    def assemble(exs):
        parts = [INSTRUCTIONS[instruction], ""]
        for a, h in exs:
            parts += [f"Article: {a}", f"Headline: {h}", ""]
        parts += [f"Article: {article}", "Headline:"]
        return "\n".join(parts)

    prompt = assemble(examples)
    if examples and n_tokens(tok, prompt) + 1 > MAX_PROMPT_TOKENS:
        prompt = assemble([(truncate_tokens(tok, a, EXAMPLE_TRUNC_TOKENS), h) for a, h in examples])
    return prompt


class ExampleSelector:
    """
    'random': k train rows drawn per target with np.random.default_rng([seed, target_id]).
    'tfidf' : the k train articles with the highest TF-IDF cosine to the target (fit on train,
              sklearn defaults + English stop words). The most similar example is placed last,
              right before the target.
    """

    def __init__(self, train_df, choice, seed=42):
        self.train = train_df.reset_index(drop=True)
        self.choice = choice
        self.seed = seed
        if choice == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(stop_words="english")
            self.X = self.vec.fit_transform(self.train.content)

    def select(self, targets, k):
        """targets: frame with id, content. Returns a list (per target) of (article, headline) pairs."""
        if self.choice == "random":
            rows = [np.random.default_rng([self.seed, int(t)]).choice(len(self.train), k, replace=False)
                    for t in targets.id]
        else:
            sims = (self.vec.transform(targets.content) @ self.X.T).toarray()
            rows = [np.argsort(-s, kind="stable")[:k][::-1] for s in sims]
        return [[(self.train.content[j], self.train.headline[j]) for j in r] for r in rows]


def prompts_for_setting(tok, setting, targets, train_df, seed=42, selector=None):
    s = parse_setting(setting)
    if s["k"] == 0:
        return [build_prompt(tok, s["instruction"], a) for a in targets.content]
    selector = selector or ExampleSelector(train_df, s["choice"], seed)
    exs = selector.select(targets, s["k"])
    return [build_prompt(tok, "headline", a, e) for a, e in zip(targets.content, exs)]
