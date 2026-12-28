# V11 error analysis

I reviewed the front and back of each missed query alongside the true and
predicted references in the [photo report](../evaluation/pill_v11_test_pairs_misses.html).
There were 21 misses among 225 pairs representing 145 IDs. The misses cover
18 IDs. The row numbers below are zero-based positions in the
[V11 results](../evaluation/pill_v11_test_pairs_results.csv) before sorting.

| Query | True rank | Visual comparison |
|---:|---:|---|
| 7 | 2 | Both brown oblong references appear to show NVR and IU. The alternate is much darker. |
| 36 | 2 | Both references have a score line separating 93 and 1060 and an unmarked reverse. The IDs share a product code. |
| 38 | 3 | The correct side reads 93 and 63. The competing one reads 93 and 1060. Very little contrast survives in the query. |
| 52 | 2 | TEVA is common to both capsules. The query's 4067 distinguishes it from 5505. The back is overexposed. |
| 53 | 7 | Another 4067 photo, upside down. The first choice reads 5506. The correct candidate fell outside V11's six rescored IDs. |
| 55 | 2 | Both white round references have the same Z-like symbol, 4236 and 40. The IDs share a product code. |
| 73 | 2 | Both pale yellow references appear to show G and 2444. The score gap is under 0.006. |
| 75 | 3 | The reverse confusion of row 73, with an especially faint numeric face. |
| 95 | 2 | Both yellow references show 93 and 7242. Segmentation and lighting differ. |
| 98 | 2 | TV and the first three digits match. Only the last digit of 7296 versus 7295 separates the two readings. |
| 121 | 2 | The opposed triangles and split 73 / 00 appear on both references. The IDs share a product code. |
| 135 | 2 | Both ring-shaped tablets show LAMICTAL XR 25. The query is much brighter than either reference. |
| 136 | 2 | The same two references trade places. Both have a yellow ring and the same apparent print. |
| 137 | 3 | Another XR 25 query, with strong shadows and the same competing product as row 136. |
| 147 | 2 | The two-tone query is dark blue and brown with pale print. The rival is green and mustard with a different imprint. |
| 153 | 8 | The blue M / N3 tablet was confused with a greener M / 51. The target missed the six-way comparison. |
| 161 | 2 | Both references show barr and 834 with a fractional marking. The IDs share a product code. |
| 196 | 2 | Both translucent capsules appear to say PA46. Strong reflections obscure the tablet surface. |
| 197 | 2 | Another PA46 query. The rival has a faint, different marking. The query is small and blurred. |
| 206 | 291 | The reference reads MP / 45. Severe blur and poor contrast leave little recoverable detail. This is a retrieval miss. |
| 221 | 2 | The small pale A / 15 tablet was confused with an orange-marked 100 mg reference. Both query faces are soft. |

## What the benchmark can distinguish

The correct ID placed second 15 times, third three times and outside the
first six three times. Scoring all 15 candidates can reach 20 of the 21 misses.
Twelve reference comparisons appear to share the same markings (rows 7, 36,
55, 73, 75, 95, 121, 135, 136, 137, 161 and 196). Four of those have the same
product code before the underscore. This visual assessment does not establish
product equivalence. The metric continues to count every wrong ID as a miss.

A score above 95% requires at least 214 correct pairs, ten more than V11.
Even correcting all nine cases outside the visually ambiguous group without
introducing any errors would give 213/225 (94.67%). This is a practical
challenge, not a mathematical ceiling.

The review informed the V12 design. No query numbers, text readings, product
codes or per-case rules from this table enter the model. Test results on this
reused split are exploratory. Confirming generalization requires new queries.

## V12 result

[Compare the photographs and both models' winners](../evaluation/v11_to_v12_review.html).
The report includes the original 21 misses and all three new errors. Each
row retains its original index from the prediction file.

V12 corrected rows 52, 95, 135, 137 and 197. Row 53 improved from seventh to
second. Row 153 stayed eighth and row 206 stayed at rank 291. Of the 12
same-marking comparisons above, three became correct. Of the other nine
cases, two became correct.

- **Row 160** dropped from first to second. Both references show barr and
  834 with a fractional marking and share a product code. The gap was 0.0014.
- **Row 188** dropped from first to second. Both yellow capsules appear to
  carry NC 200 on one half and have a blank reverse.
- **Row 193** dropped from first to second. The orange tablets share PLIVA,
  but the correct numeric suffix is 328 and the competing one reads 397.

The three changes leave 19 errors across 18 IDs. Thirteen targets were
second, four were third and two were outside the first five. Eleven of
the 19 remaining errors have matching apparent imprints on the two
references. Those are priority cases for independent catalog review.
Resolving genuine appearance collisions may require an additional input
such as the package identifier. No such input or relaxed matching rule
was used to score V12. For the remaining imprints, more reviewed examples
of close digit strings under varied lighting would directly address the
observed differences. Any further model comparison should include a
fresh group of products and independently collected consumer photos.
