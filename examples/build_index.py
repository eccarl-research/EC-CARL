import argparse
from pathlib import Path

from corroboration_bias.full_corpus import BM25_BACKEND_ID
from corroboration_bias.full_corpus.bm25 import build_bm25_index
from corroboration_bias.full_corpus.config import Bm25Config, Bm25CorpusConfig, CorpusConfig
from corroboration_bias.full_corpus.corpus import prepare_corpus


def main():
    parser = argparse.ArgumentParser(description="Build an EC-CARL SQLite BM25 index.")
    parser.add_argument("wiki_tsv", type=Path)
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("--source-sha256")
    args = parser.parse_args()

    corpus = CorpusConfig(
        corpus_id="wiki18",
        source_path=args.wiki_tsv,
        format="dpr_wiki18_tsv",
        chunk_id_prefix="wiki18",
        artifact_dir=args.artifact_dir / "corpus",
        shard_rows=100_000,
        expected_source_sha256=args.source_sha256,
    )
    bm25 = Bm25Config(
        backend_id=BM25_BACKEND_ID,
        index_dir=args.artifact_dir / "bm25",
        title_weight=1.0,
        text_weight=1.0,
        batch_size=10_000,
    )
    config = Bm25CorpusConfig(corpus=corpus, bm25=bm25)
    prepare_corpus(config)
    build_bm25_index(config)
    print(corpus.manifest_path)
    print(bm25.index_dir)


if __name__ == "__main__":
    main()
