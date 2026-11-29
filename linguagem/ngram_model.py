import math
from collections import Counter, defaultdict

import pandas as pd

from linguagem.corpus import load_corpus_documents, split_corpus_train_val
from linguagem.vocabulary import (
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    decode_tokens,
    encode_sentences,
    train_bpe_tokenizer,
)
from ml.data_pipeline import format_table


class NGramLanguageModel:
    """Autoregressive n-gram language model with Add-alpha smoothing and optional interpolation."""

    def __init__(self, order=2, alpha=1.0, backoff_model=None, interp_weight=1.0):
        if order < 1:
            raise ValueError("order must be >= 1.")
        if alpha <= 0:
            raise ValueError("alpha must be > 0 to avoid zero probabilities.")
        if not 0.0 <= interp_weight <= 1.0:
            raise ValueError("interp_weight must be between 0.0 and 1.0.")
        self.order = order
        self.alpha = alpha
        self.backoff_model = backoff_model
        self.interp_weight = interp_weight
        self.vocab_size = 0
        self.context_counts = Counter()
        self.ngram_counts = defaultdict(Counter)

    def _pad(self, seq):
        return [BOS_TOKEN] * (self.order - 1) + seq

    def _extract_context(self, tokens):
        prefix_len = self.order - 1
        if prefix_len == 0:
            return ()
        padded = [BOS_TOKEN] * max(0, prefix_len - len(tokens)) + list(tokens)
        return tuple(padded[-prefix_len:])

    def fit(self, train_sequences, vocab):
        """Estimate context and n-gram counts strictly from training sequences."""
        # BOS is only conditioning context, never a predicted target token.
        self.vocab_size = len(vocab - {BOS_TOKEN})
        self.context_counts.clear()
        self.ngram_counts.clear()

        prefix_len = self.order - 1
        for seq in train_sequences:
            padded = self._pad(seq)
            for i in range(prefix_len, len(padded)):
                ctx = tuple(padded[i - prefix_len : i])
                target = padded[i]
                self.context_counts[ctx] += 1
                self.ngram_counts[ctx][target] += 1
        return self

    def probability(self, target, context=()):
        """Compute smoothed (and optionally interpolated) conditional probability P(target | context)."""
        numerator = self.ngram_counts[context][target] + self.alpha
        denominator = self.context_counts[context] + self.alpha * self.vocab_size
        base_prob = numerator / denominator

        if self.backoff_model is not None and self.interp_weight < 1.0:
            lower_prob = self.backoff_model.probability(target, context[1:])
            return self.interp_weight * base_prob + (1.0 - self.interp_weight) * lower_prob
        return base_prob

    def evaluate(self, sequences):
        """Compute average cross-entropy loss (nats) and perplexity."""
        total_nll = 0.0
        total_tokens = 0
        prefix_len = self.order - 1

        for seq in sequences:
            padded = self._pad(seq)
            for i in range(prefix_len, len(padded)):
                ctx = tuple(padded[i - prefix_len : i])
                prob = self.probability(padded[i], ctx)
                total_nll -= math.log(prob)
                total_tokens += 1

        ce_nats = total_nll / total_tokens
        return {
            "tokens": total_tokens,
            "cross_entropy": ce_nats,
            "perplexity": math.exp(ce_nats),
        }

    def predict_next(self, tokenizer, prompt, vocab, top_k=3):
        """Return top-k readable next-token candidates for a text prompt."""
        tokens = tokenizer.encode(prompt).tokens
        ctx = self._extract_context(tokens)
        candidates = [t for t in vocab if t not in (BOS_TOKEN, UNK_TOKEN)]
        scored = [(t, self.probability(t, ctx)) for t in candidates]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return ctx, scored[:top_k]

    def generate_text(self, tokenizer, prompt, vocab, max_tokens=16):
        """Greedily generate continuation tokens until </s>, cycle, or max_tokens."""
        out = list(tokenizer.encode(prompt).tokens)
        candidates = sorted(vocab - {BOS_TOKEN, UNK_TOKEN})
        seen_steps = set()

        for _ in range(max_tokens):
            ctx = self._extract_context(out)
            best_tok = max(candidates, key=lambda t: (self.probability(t, ctx), t))

            has_signal = self.ngram_counts[ctx][best_tok] > 0 or (
                self.backoff_model is not None
                and self.backoff_model.ngram_counts[ctx[1:]][best_tok] > 0
            )
            if best_tok == EOS_TOKEN or not has_signal:
                break
            if self.order > 1 and (ctx, best_tok) in seen_steps:
                break
            seen_steps.add((ctx, best_tok))
            out.append(best_tok)

        return decode_tokens(tokenizer, out)


def run_q3_experiment():
    """Train BPE tokenizer and compare n-gram language models on train/validation."""
    docs = load_corpus_documents()
    train_sents, val_sents = split_corpus_train_val(docs)

    tokenizer = train_bpe_tokenizer(train_sents)
    vocab = set(tokenizer.get_vocab().keys())
    train_seqs, train_tokens, train_unk = encode_sentences(tokenizer, train_sents)
    val_seqs, val_tokens, val_unk = encode_sentences(tokenizer, val_sents)

    bigram_backoff = NGramLanguageModel(order=2, alpha=0.05).fit(train_seqs, vocab)

    configs = [
        ("Unigram_a1.0", NGramLanguageModel(order=1, alpha=1.0)),
        ("Bigram_a1.0", NGramLanguageModel(order=2, alpha=1.0)),
        ("Bigram_a0.01", NGramLanguageModel(order=2, alpha=0.01)),
        ("Trigram_a0.01", NGramLanguageModel(order=3, alpha=0.01)),
        (
            "Trigram_Interp",
            NGramLanguageModel(
                order=3, alpha=0.02, backoff_model=bigram_backoff, interp_weight=0.6
            ),
        ),
    ]

    models = {}
    rows = []
    for name, lm in configs:
        lm.fit(train_seqs, vocab)
        models[name] = lm
        tr_eval = lm.evaluate(train_seqs)
        va_eval = lm.evaluate(val_seqs)
        rows.append({
            "model": name,
            "order": lm.order,
            "alpha": lm.alpha,
            "train_ce": tr_eval["cross_entropy"],
            "train_ppl": tr_eval["perplexity"],
            "val_ce": va_eval["cross_entropy"],
            "val_ppl": va_eval["perplexity"],
        })

    corpus_stats = {
        "vocab_size": tokenizer.get_vocab_size(),
        "train_sentences": len(train_sents),
        "val_sentences": len(val_sents),
        "train_tokens": train_tokens,
        "train_unk": train_unk,
        "val_tokens": val_tokens,
        "val_unk": val_unk,
    }
    return tokenizer, vocab, models, pd.DataFrame(rows), corpus_stats


def main():
    tokenizer, vocab, models, results_df, stats = run_q3_experiment()

    print("=== Corpus & BPE Tokenizer Summary (Train Only) ===")
    print(
        f"Vocab: {stats['vocab_size']} | "
        f"Train: {stats['train_sentences']} sents ({stats['train_tokens']} tokens, {stats['train_unk']} UNK) | "
        f"Val: {stats['val_sentences']} sents ({stats['val_tokens']} tokens, {stats['val_unk']} UNK)"
    )

    print("\n=== N-Gram Evaluation on BPE Tokens ===")
    print(format_table(results_df))

    print("\n=== Next-Token Predictions & Sentence Generation ===")
    prompts = ("California", "San Francisco", "The housing shortage", "A census block")
    for prompt in prompts:
        print(f"\nPrompt: '{prompt}'")
        for name in ("Unigram_a1.0", "Bigram_a0.01", "Trigram_Interp"):
            _, top = models[name].predict_next(tokenizer, prompt, vocab, top_k=3)
            top_str = ", ".join(f"{tok} ({prob:.1%})" for tok, prob in top)
            gen = models[name].generate_text(tokenizer, prompt, vocab)
            print(f"  {name:<14} | Top-3: {top_str}")
            print(f"  {'':<14} | Text : {gen}")


if __name__ == "__main__":
    main()
