# Optional ruled annotation component review

`--component-layout-review` emits source-coordinate evidence only. Regular
vertical ruled layouts (at least three detected vertical rules and four row
cuts) are the limited supported scope; otherwise the full source is returned as
unresolved. The component thickness is measured from the distance transform and
compared with the median thickness of central glyph-sized components. A small,
thin, lateral component with at least two nearby same-side weak components is a
reading-annotation hypothesis, not a semantic fact. A whole component with
ambiguous cell ownership remains unresolved rather than being split. The
classes are mutually exclusive and their union is exactly the observed binary
ink. The source remains available separately. No handwriting recognition,
stroke order, pressure or velocity path consumes the review masks.

Independent annotated ruled copy evaluation recovered all 8,897 known
main-glyph pixels (prior 8,793) and removed 1,236 known annotation pixels and
256 known rule pixels from the density mask's main hypothesis; all 1,944 known
main skeleton vertices and 1,958 observed edges remained. These are partial
component-level labels only. General handwriting and cursive layout results
remain poor and the review must not be used as an automatic removal operation.
