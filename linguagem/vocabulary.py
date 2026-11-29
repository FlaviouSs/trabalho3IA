from tokenizers import Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from linguagem.corpus import load_corpus_documents, split_corpus_train_val

BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
UNK_TOKEN = "<UNK>"
DEFAULT_VOCAB_SIZE = 2500
DEFAULT_MIN_FREQ = 2

def train_bpe_tokenizer(
    train_sentences,
    vocab_size=DEFAULT_VOCAB_SIZE,
    min_frequency=DEFAULT_MIN_FREQ,
):
    """Train a BPE subword tokenizer strictly on training sentences."""

    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN, continuing_subword_prefix="##"))

    # Normalize Unicode compatibility forms and lowercase all text.
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFKC(),
        normalizers.Lowercase(),
    ])
    # Split on whitespace and punctuation boundaries before BPE merges.
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    # Reconstruct merged subwords (e.g., 'colon' + '##ization' -> 'colonization').
    tokenizer.decoder = decoders.WordPiece(prefix="##")

    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[BOS_TOKEN, EOS_TOKEN, UNK_TOKEN],
        continuing_subword_prefix="##",
    )
    tokenizer.train_from_iterator(train_sentences, trainer=trainer)
    return tokenizer

def encode_sentences(tokenizer, sentences):
    """Encode sentences into BPE token sequences ending with </s>."""
    encoded = []
    total_tokens = 0
    unk_count = 0

    for sentence in sentences:
        tokens = tokenizer.encode(sentence).tokens
        total_tokens += len(tokens)
        unk_count += sum(1 for tok in tokens if tok == UNK_TOKEN)
        encoded.append(tokens + [EOS_TOKEN])

    return encoded, total_tokens, unk_count

def decode_tokens(tokenizer, tokens):
    """Decode BPE token sequence (excluding control markers) back to readable text."""
    ids = []
    for tok in tokens:
        if tok in (BOS_TOKEN, EOS_TOKEN):
            continue
        tok_id = tokenizer.token_to_id(tok)
        if tok_id is not None:
            ids.append(tok_id)
    return tokenizer.decode(ids)

def main():

    documents = load_corpus_documents()
    train_sents, val_sents = split_corpus_train_val(documents)

    tokenizer = train_bpe_tokenizer(train_sents)
    _, train_total, train_unk = encode_sentences(tokenizer, train_sents)
    val_encoded, val_total, val_unk = encode_sentences(tokenizer, val_sents)
    
    print("=== BPE Subword Tokenizer Summary (Trained Strictly on Train) ===")
    print(f"Vocabulary size (with special tokens): {tokenizer.get_vocab_size()}")
    print(f"Train tokens:      {train_total} | <UNK>: {train_unk} ({train_unk / train_total:.3%})")
    print(f"Validation tokens: {val_total} | <UNK>: {val_unk} ({val_unk / val_total:.3%})")




if __name__ == "__main__":
    main()
