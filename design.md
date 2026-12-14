# Design

## Data and cutoff

I used the four supplied CSVs only. The portfolio matrix uses 13F holdings for 31 December 2025, which were public before the 2 March 2026 cutoff. I did not use the hidden March or June 2026 evaluation holdings, or information published after the cutoff. I also did not use an external file or pretrained language model, so `external.parquet` is omitted.

## Shared 16-dimensional space

The first eight coordinates are a cold-start profile. I assign each stock to one of eight broad groups using deterministic first-match keyword rules on the supplied ticker and company name. The full rules and the mapping from 16 fine labels to eight groups are in `make_vectors.py`. A stock receives a one-hot vector in these coordinates. A 2026 IPO therefore has a usable vector even though it has no historical holdings. This is an approximate name-based classification, not a claimed SEC SIC code.

For the collaborative part, I form a manager-by-stock matrix over the 200 managers and the 153 established and 2025 IPO stocks. Each observed December position is `log(1 + value_usd)`; an absent row is zero. I use the rank-eight truncated SVD, which minimizes the squared reconstruction error among rank-eight matrices. The manager and stock factors are the left and right singular vectors scaled by the square root of their singular values. I normalize these factors before use.

Each manager vector concatenates its normalized eight-group exposure profile and its normalized eight-factor collaborative profile, scaled by `sqrt(0.20)` and `sqrt(0.80)`, then normalizes the full vector. A stock already trading by December 2025 uses the corresponding concatenation. A 2026 IPO gets its one-hot group profile and zeros in the collaborative coordinates. All comparisons use cosine only.

## Validation and limits

I selected the 20% profile / 80% collaborative blend from forward checks on the supplied 2025 data. In a historical cold-start analogue using the 2025 H2 listings, 22 listings met the three-holder threshold: mean Test 1-style AUC was 0.6593 versus 0.6285 for the earlier 16-group model. Across 5,627 eligible listing-pair comparisons, Test 2-style accuracy was 0.6894 versus 0.6507. In a Q3-to-Q4 2025 established-stock holdout, after excluding stocks with fewer than three new holders, 128 managers had scorable results; mean popularity-grouped AUC was 0.6039 versus 0.5318 for the earlier sector-only method. These are limited historical analogues, not official 2026 scores; corporate-action exclusions could not be reproduced from the supplied files.

The model captures broad groups and co-holding patterns, but cannot identify company-specific interest for a new issuer beyond its name-based group. Missing 13F rows are treated as zeros in the factorization even though they do not prove disinterest. Sixteen dimensions also discard detail. The results therefore do not establish a particular grade.
