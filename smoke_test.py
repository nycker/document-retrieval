"""Test Sentence Transformers on CPU with Hugging Face offline mode enabled."""

import argparse
import os
from pathlib import Path


SENTENCES = ["Python code", "Python code example", "Ocean waves"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Existing local SentenceTransformer model folder")
    args = parser.parse_args()

    if args.model_dir is not None and not (args.model_dir / "modules.json").is_file():
        parser.error("--model-dir must point to a saved SentenceTransformer folder with modules.json")

    # Set this before importing the package so the Hub client starts in offline mode.
    os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import BoW

    if args.model_dir is None:
        vocab = ["python", "code", "example", "ocean", "waves"]
        model = SentenceTransformer(modules=[BoW(vocab)], device="cpu", local_files_only=True)
        label = "Built-in bag-of-words model"
    else:
        model = SentenceTransformer(str(args.model_dir.resolve()), device="cpu", local_files_only=True)
        label = str(args.model_dir)

    embeddings = model.encode(SENTENCES, convert_to_tensor=True, show_progress_bar=False)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(SENTENCES) or embeddings.shape[1] == 0:
        raise RuntimeError(f"Unexpected embedding shape: {tuple(embeddings.shape)}")

    similarities = model.similarity(embeddings, embeddings)
    if not torch.isfinite(embeddings).all() or not torch.isfinite(similarities).all():
        raise RuntimeError("Encoding or similarity returned non-finite values.")
    if args.model_dir is None and not (similarities[0, 1] > similarities[0, 2]):
        raise RuntimeError("Expected the sentences sharing words to score higher.")

    print(f"Offline smoke test passed ({label}).")
    print(f"Embedding shape: {tuple(embeddings.shape)}")
    print(f"Similarity matrix for {SENTENCES}:")
    print(similarities)


if __name__ == "__main__":
    main()
