# Steady Moments

Compute bias-corrected sample skewness and sample **excess** kurtosis from decimal input. Process independent partitions and merge their summaries in any order. Decimal input never passes through binary floating point. The count and four power sums are exact integers at a shared decimal scale.

## Try it

Python 3.10+ and the standard library are sufficient. All commands run offline. With no path, input comes from standard input. Files contain one decimal per line unless you specify a CSV column.

```sh
python steady_moments.py summarize examples/left.txt examples/right.txt --exact
python steady_moments.py partial examples/left.txt > left.json
python steady_moments.py partial examples/right.txt > right.json
python steady_moments.py merge left.json right.json --exact
python steady_moments.py summarize --column latency --skip-missing observations.csv
python -m unittest -v test_steady_moments
```

The included examples contain three instances of 0.1 and one instance of 0.2. Both direct and merged results give skewness 2 and excess kurtosis 4. `merge --partial` emits another reusable state for hierarchical reduction. Use `-` for exactly one piped input among named files. Each merge input must contain one complete state document. Feed disjoint partitions once each; state files carry no row IDs and cannot detect overlapping inputs.

## Input, outputs and limits

- UTF-8 files, optional BOM. For CSV use unique header names and consistently sized comma-delimited rows. Numeric tokens may have a sign, decimal point and optional base-ten exponent. Up to 64 coefficient digits (including lexical leading zeros) and exponent magnitudes through 120 are accepted. At most three exponent digits are allowed. Whitespace around a token is trimmed. Missing means an empty token or literal `NA`. The default rejects missing values. `--skip-missing` counts and omits them. NaN, infinities and malformed values are errors.
- Up to 2^63−1 rows including skipped entries. Processing streams the raw inputs. Intermediate states contain four signed integer sums, a decimal scale, the accepted count and skipped count. Use states from trusted Steady Moments jobs; structural checks cannot prove the provenance of aggregate data.
- `count` is the valid observation count. Output statistics are decimal strings, with display precision controlled by `--digits 1..100` (default 34). With `--exact`, the skew sign and squared skewness plus exact excess kurtosis are provided as reduced rational strings. Skewness itself can be irrational. Decimal formatting is approximate; the certificates preserve the mathematical result.
- Insufficient observations yield JSON null: skewness requires at least three, excess kurtosis at least four. A finite constant sample returns zero for each statistic once its minimum count is met. This is an explicit convention for a zero sample variance. Truly different decimal tokens remain different even at extreme offsets; alternate spellings of the same value do not create variation. Exit 0 means a report or reusable state was produced, 2 means input or usage error.
- The input contract describes decimal data as written. It cannot recover digits already rounded by a data producer. Scientific and business interpretation of sample moments, near-constant or otherwise, remains a separate question.

## Calculation

Let `S_k` be the sum of the kth powers of the scaled integer observations and `n` their count. A scale change from s to s+d multiplies each sum by 10^(k·d). After alignment each sum and count is added componentwise. At finalization all subtraction takes place with exact integer arithmetic. With sample variance `v = sum((x-mean)^2)/(n-1)`, the finite nonconstant results are

```text
skew = n / ((n-1)(n-2)) * sum((x-mean)^3) / v^(3/2)
kurt = n(n+1) / ((n-1)(n-2)(n-3)) * sum((x-mean)^4) / v^2
       - 3(n-1)^2 / ((n-2)(n-3))
```

A separate regression reference constructs exact rational observations, computes their mean, centers every observation and applies these formulas. Tests compare exact certificates, exercise reordered and differently grouped serialized states, and include a one-outlier series at a scale that binary floats would collapse.

## Motivation and scope of verification

[Apache Beam issue #42659](https://github.com/apache/beam/issues/42659), reported by sakshammalik260-cse, documents partition-dependent results on a finite constant column. In [Beam's pinned source](https://github.com/apache/beam/blob/287acaf5b221759da4c042f7bfffdd32e82e8734/sdks/python/apache_beam/dataframe/frames.py#L1747-L1868), per-partition floating-point moments reach a zero-variance branch only when the merged second moment is exactly zero. With 60 copies of binary64 0.1, a tiny residual is divided by a power of another tiny residual.

Using the pinned, unmodified `compute_moments` and `combine_moments` functions for both statistics with pandas 2.2.3 and NumPy 2.4.4 gave:

| Layout for the same 60 values | Beam skewness | Beam excess kurtosis |
| --- | ---: | ---: |
| One partition of 60 | 1.025826 | −2.070175 |
| Two partitions of 30 | −1.025826 | −2.070175 |
| Six partitions of 10 | 0 | 0 |
| Sixty singletons | 0.412545 | −0.387192 |

pandas 2.2.3 returned 0 and 0 on the constant series. On a nonconstant sample of 59 identical binary floats and one adjacent representable float, the centered exact reference gave squared skewness 60 and excess kurtosis 60; pandas 2.2.3 returned 0 and 0. Steady Moments defines its own exact-decimal behavior and does not promise bitwise pandas compatibility. The checks here exercised Beam's numeric functions, not a deployed runner. No Beam source or proposed PR implementation is shipped. Steady Moments is independent of the [Apache-licensed Beam project](https://github.com/apache/beam/blob/287acaf5b221759da4c042f7bfffdd32e82e8734/LICENSE) and is distributed under [Apache-2.0](LICENSE).
