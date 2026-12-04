# Gallery: SNN vs ResNet-34 (improved models, seed 0), CUB test

Selection fixed before looking (rng seed 2026): 3 images per group. ✓ = per-image annotation says present, ✗ = absent, ? = part not visible. Contribution = head weight for the SNN's predicted class x concept probability. Deletion = concept probability set to 0.

## Example 1 (both correct) ![](ex01.png)

True **Least Auklet**; SNN Least Auklet (0.97); ResNet-34 Least Auklet (0.99). Top concepts: breast pattern: striped 1.00 ✗, belly color: grey 0.94 ✗, underparts color: grey 0.93 ✗, forehead color: grey 0.91 ✗, bill shape: cone 1.00 ✓. Delete top-1 -> Least Auklet; top-3 -> Least Auklet.

## Example 2 (both correct) ![](ex02.png)

True **Olive sided Flycatcher**; SNN Olive sided Flycatcher (0.88); ResNet-34 Olive sided Flycatcher (0.88). Top concepts: breast pattern: multi-colored 0.98 ✗, leg color: black 1.00 ?, belly color: grey 0.82 ✓, upper tail color: grey 0.87 ✓, underparts color: grey 0.76 ✓. Delete top-1 -> Olive sided Flycatcher; top-3 -> Olive sided Flycatcher.

## Example 3 (both correct) ![](ex03.png)

True **Palm Warbler**; SNN Palm Warbler (0.64); ResNet-34 Palm Warbler (0.81). Top concepts: wing pattern: striped 0.99 ✓, throat color: yellow 0.86 ✓, primary color: yellow 0.90 ✓, underparts color: yellow 0.86 ✗, bill shape: all-purpose 1.00 ✓. Delete top-1 -> Palm Warbler; top-3 -> Palm Warbler.

## Example 4 (only SNN correct) ![](ex04.png)

True **Eastern Towhee**; SNN Eastern Towhee (0.28); ResNet-34 Winter Wren (0.38). Top concepts: wing color: white 0.75 ✗, wing pattern: multi-colored 1.00 ✗, underparts color: white 1.00 ✓, tail pattern: solid 1.00 ?, belly color: white 1.00 ✓. Delete top-1 -> Eastern Towhee; top-3 -> Bank Swallow.

## Example 5 (only SNN correct) ![](ex05.png)

True **Belted Kingfisher**; SNN Belted Kingfisher (0.93); ResNet-34 Ringed Kingfisher (0.84). Top concepts: breast pattern: multi-colored 1.00 ✗, bill shape: dagger 1.00 ✗, tail shape: notched tail 0.99 ✗, back color: grey 0.96 ✓, primary color: white 0.98 ✗. Delete top-1 -> Belted Kingfisher; top-3 -> Belted Kingfisher.

## Example 6 (only SNN correct) ![](ex06.png)

True **Sayornis**; SNN Sayornis (0.63); ResNet-34 Mockingbird (0.27). Top concepts: head pattern: plain 0.94 ✗, upper tail color: black 1.00 ?, leg color: black 0.98 ✗, under tail color: black 0.92 ?, bill shape: all-purpose 1.00 ✓. Delete top-1 -> Sayornis; top-3 -> Sayornis.

## Example 7 (only ResNet-34 correct) ![](ex07.png)

True **Black Tern**; SNN Northern Fulmar (0.21); ResNet-34 Black Tern (0.98). Top concepts: upper tail color: grey 0.88 ✓, bill shape: hooked seabird 0.97 ✗, tail pattern: solid 0.99 ✓, head pattern: plain 1.00 ✗, primary color: grey 1.00 ✓. Delete top-1 -> Long tailed Jaeger; top-3 -> Long tailed Jaeger.

## Example 8 (only ResNet-34 correct) ![](ex08.png)

True **Red eyed Vireo**; SNN Least Flycatcher (0.27); ResNet-34 Red eyed Vireo (0.60). Top concepts: underparts color: white 0.99 ✓, upperparts color: grey 0.85 ✗, throat color: white 0.78 ✓, bill shape: all-purpose 1.00 ✓, wing shape: rounded-wings 0.76 ✗. Delete top-1 -> Least Flycatcher; top-3 -> Yellow bellied Flycatcher.

## Example 9 (only ResNet-34 correct) ![](ex09.png)

True **Canada Warbler**; SNN Yellow breasted Chat (0.19); ResNet-34 Canada Warbler (0.46). Top concepts: upperparts color: brown 0.50 ✗, underparts color: yellow 1.00 ✓, primary color: yellow 1.00 ✓, breast color: yellow 0.99 ✓, belly color: yellow 1.00 ✓. Delete top-1 -> Yellow breasted Chat; top-3 -> Yellow breasted Chat.

## Example 10 (both wrong) ![](ex10.png)

True **Least Flycatcher**; SNN Western Wood Pewee (0.36); ResNet-34 Western Wood Pewee (0.23). Top concepts: breast color: grey 0.86 ✓, throat color: grey 0.75 ✓, forehead color: grey 0.93 ✓, nape color: grey 0.99 ✓, under tail color: grey 0.68 ✓. Delete top-1 -> Western Wood Pewee; top-3 -> Least Flycatcher.

## Example 11 (both wrong) ![](ex11.png)

True **Vesper Sparrow**; SNN American Pipit (0.34); ResNet-34 Savannah Sparrow (0.82). Top concepts: throat color: buff 0.96 ?, nape color: buff 1.00 ?, under tail color: buff 1.00 ?, primary color: buff 1.00 ✓, upper tail color: buff 0.85 ?. Delete top-1 -> American Pipit; top-3 -> Lincoln Sparrow.

## Example 12 (both wrong) ![](ex12.png)

True **Magnolia Warbler**; SNN Blue headed Vireo (0.22); ResNet-34 Nashville Warbler (0.68). Top concepts: forehead color: grey 1.00 ✗, crown color: grey 1.00 ✗, leg color: grey 0.94 ✗, upperparts color: black 0.99 ✓, back color: grey 1.00 ✗. Delete top-1 -> Blue headed Vireo; top-3 -> Nashville Warbler.

## Summary of the shown concepts

Of the 96 top concepts shown: 45 present in the image, 37 absent, 14 not visible (per-image annotation). Class changed after deleting the top-1 concept in 1/12 examples, top-3 in 6/12. (12 randomly chosen examples: an illustration, not a statistic.)
