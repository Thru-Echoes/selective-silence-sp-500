# Call pilot: encoder setups measured on the candidate REAP input

EXPLORATORY. Driver: `scripts/run_call_pilot.py prep-embed`.

Every candidate passage (explore-side presidential spoken passages and the
parsed call passages of the 10 pilot companies) is embedded with each
candidate encoder setup in `diagnostics.json`: e5-large-v2 with its
`query: ` prefix (the AI-art case study's encoder) and OpenAI's
`text-embedding-3-large`. A larger open-weight model (Qwen3-Embedding-8B) was
timed and left out: at about 1.9 seconds per passage on the machine used,
it would add hours for each run. The embeddings are kept in the embedding
cache outside the repository; their hashes are in `bundle.json`.

`diagnostics.json` describes what a passage's 10 nearest neighbours share
with it (source, company, call section, source and term, document type, a
keyword family), against the share expected from passages of other
documents drawn at random, and how much the neighbour sets of two setups
agree. These need no topic labels. The keyword family is a lexical proxy,
not a topic label. No REAP run uses these embeddings yet; the encoder is
chosen before any REAP run.
