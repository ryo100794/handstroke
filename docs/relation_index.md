# Spatial relation candidate expansion review

Opt-in independent retrieval, existing recognition and dictionary stroke
reconstruction unchanged. 6,623 labels, two dictionary vector variants,
1,964-dimensional pair/spatial descriptor. Soft lines are compared by
multi-sample bidirectional support so fragmented lines do not require
one-to-one assignment. Axis error scales with the common line length;
short detached dots retain positional evidence. Relative line position
and axial relationships, connection/crossing locations, and geometry
partitions are separately represented. Complexity-aware mode additionally
penalizes total geometric support and connection mismatch (not count of
fragments). Candidate set = legacy top50 union new shortlist80, capped by
existing geometry work budget. No truth label appears in search.
Recognized token, physical motion and stroke order are separate matters.
All working ink retained; legacy small-component filtering is a separate
uncertain mask; raw source/working/uncertain masks all preserved.

Actual tests: diagnostic 24 and 10 fixed brush crops plus 77 previously
unused character cells on 3 previously accessed official brush manuscript
pages (Zhu 24, Dong 25, Wen 28). No new independent writer claim.
Original relation experiment, 49 new cells: legacy Top1/5 = 17/24,
legacy/relation fusion (35%) 14/24. Complexity-aware variant on all 77:
legacy Top1/5/50 = 27/35/41; relation-only 18/28/47; 50% rank fusion
25/35/47; union candidate presence 51/77. Wen additional 28 cells were
frozen before complexity-aware scoring, legacy Top1/5 10/11,
new 9/11. Thus useful candidate expansion, NOT a better top-1
recognizer; default remains unchanged. Agreement alone on Wen only
5/8 correct, strong-margin agreement 2/3, not calibrated confidence.
All 111 fixed inputs processed without budget failures, max union 127.
Index construction ~18–22 s, median extra query ~.33–.43 s, in-memory
float32 index, no source copies in Git.

Diagnostic failure stone: observed total geometry arc 3.38,
Stone dictionary 3.77, wrong rank1 嬪 7.02. Existing
normalized support allowed overly complex candidates; complexity penalty
restored 石 to rank1 in the independent geometry option (not general
recognition improvement). Wall textual transcription versus actual ink
appears to lack lower 土; 華 and 振 have possible edge sliver ink.
No alternate labels used as true source. See evidence figure.
Use:
```bash
PYTHONPATH=src python -m handstroke.relation_index input.png comparison.json --index-dir INDEX --structured
```
This diagnostic always emits review-only candidates; downstream stroke
order and brush replay are unchanged. Four synthetic checks on
fragmentation, crossing, short marks and complexity. Real evidence,
images and experimental logs remain private.
