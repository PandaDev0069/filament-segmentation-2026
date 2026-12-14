# Counting solar filaments in full-disk H-alpha observations

Spoken English • Piper Lessac medium • 14 December 2026

## 01 · Counting solar filaments

Look at the curved dark lines on this image of the Sun. A person can follow a line across a faint gap, yet a segmentation algorithm may count the two ends separately. A second difficulty is deciding when two nearby lines belong to different objects. I will show how we tested those decisions on real images, from the first contrast filters through our latest experiments with learned connections. The warm color on this opening image is for display. Our models use the original intensity measurements.

## 02 · What changes when we count objects?

Here is the central finding. We compared a classical filter with a neural network on the same one hundred and forty-five images. Look at the lower right part of the plot. Every orange triangle is an image where overlap improved, yet the object score fell. There are thirty-seven such cases. Our question is what we can do after predicting foreground pixels to avoid breaking or combining filaments. We investigated the effect of changing candidate generation, scoring candidate regions, and learning which adjacent pixels belong together.

## 03 · One observation can have several annotations

The competition edition of MAGFiLO contains seven hundred and seven labeled observations. Each image has two thousand and forty-eight pixels along each side. An expert annotates individual structures, and different experts can annotate the same observation. On the right you can see why the count of annotation records exceeds the number of images. We score each available annotation separately. We then average within the observation, so that three people labeling the same image do not give it three times the influence.

## 04 · Follow one dark structure across the disk

Start at the yellow box on the left. It marks the upper left part of the solar disk. The middle panel enlarges that exact area. Follow the dark structure from its narrow upper tip, through the wider middle, and down toward the lower edge. The blue outline of the filled region on the right follows the expert's annotation. Notice the changing width and the short branches. A single rectangular detection would tell us where to look, but would give little information about that detailed shape.

## 05 · Even the reference boundary is uncertain

We now move to a much smaller filament. The two panels on the right show independent annotations of exactly the same pixels. The first observer follows the dark center and a small upper branch. The second includes a wider area. The difference is one hundred and eighty-five pixels, which is substantial for a structure of this size. We keep both interpretations for evaluation. To make the calculation on the next slide easy to follow, we will use the first observer's mask.

## 06 · Pixel overlap depends on the denominator

Compare the cyan reference and green prediction. In the last panel, green means that the two agree. Orange marks extra pixels, and blue marks the few missed pixels. The intersection contains two hundred and sixty-four pixels. The union contains five hundred and seventy-four. Dividing the intersection by the union gives an intersection over union, or IoU, of about zero point four six. Dice counts the intersection twice and divides by the two mask areas added together. Here it is about zero point six three. Both values describe the same pair of masks.

## 07 · Matching separates shape from recognition

Here are all three objects for that observer. The first two overlaps exceed one half. The last example falls below the strict threshold, so we have two matches, one extra prediction and one missed reference. Precision and recall each equal two thirds in this particular example. Segmentation quality averages the two matched overlaps. Recognition quality compares the number of matches with the average of the two object counts. Their product is panoptic quality, or PQ. It is about zero point four seven. A failed match affects recognition even if many foreground pixels agree.

## 08 · How the research question changed

The timeline begins with a baseline submission and full-resolution detection. The tiled experiments then raised the question of how to evaluate a complete solar image. By November, combining two segmentation networks had made it practical to test alternative rules on saved probability maps. The final group of experiments used compact networks on full disks. This gave us a way to test the effects of thresholds, grouping and structure supervision without starting a large detector run for every change.

## 09 · Compare methods within a common evaluation set

Read across each row. The detector series reports on seventy-two images and the hybrid series on ninety-three. Each pools match counts before calculating its score. The local series gives equal weight to each of one hundred and forty-five images. We separated the training and validation observations by date. For the structure study we also reserved one hundred and fifteen development images for calibration. A larger number in one row cannot by itself establish a better architecture across rows. The samples and the calculation both change.

## 10 · Five submissions failed the mask format check

In the submission history, the crosses along the bottom mark files that received no score. We decoded the masks from all thirty-two original files. Each of the five rejected files assigned some pixels to more than one instance. One useful detector run, version nine, had a local report but no matching original submission. We recovered its output, verified that its masks were disjoint, and submitted that file after the deadline. It scored zero point three four publicly and zero point three two privately. We keep that test separate from the original record.

## 11 · A local improvement can disappear on the test set

The first hybrid training run produced nonfinite values. Restoring full precision in the dense network resolved the numerical failure. Follow the two middle columns from H2 to H3. The local pooled score increased, while the private score slipped from zero point three five to zero point three four. Two later attempts refined the candidate regions using prompts or rectangular crops. Neither reached the predeclared calibration improvement of one hundredth, so their exported predictions stayed unchanged. The archive confirms this through identical file hashes.

## 12 · Correct brightness before detecting dark regions

Return to the dark structure near the upper left limb. The panels show how it changes as we process the observation. A median filter suppresses small fluctuations. A radial profile and a cubic surface correct systematic brightness variation. Local histogram equalization and normalization then make the structure stand out from its surroundings. We traced the disk and intensity correction ideas to chapter two of Yuan's dissertation. The project added its own contrast processing. Repeating this pipeline reproduced the stored input pixel for pixel.

## 13 · The classical filter proposes dark components

In the first enlargement, gray represents a zero response to the signed Laplacian. The filter compares the center pixel with its eight neighbors. We split a dark range of intensities into twenty intervals and use the upper edge of the interval with the strongest mean response. Look at how many bright specks remain just after thresholding. Size, extent and limb conditions bring the total from eight thousand eight hundred and thirty-seven components to twenty-three across the full disk. This classical branch had morphological closing disabled.

## 14 · Learn foreground probability at full resolution

Follow the contracting path from left to right. At each of the three pooling steps, spatial resolution falls and the number of feature channels increases. The expanding path uses bilinear interpolation. Each dashed line brings fine details from an earlier layer into the corresponding decoder block. The crop on the left is a real network input, and the one on the right shows the predicted foreground probability at the same position. This output has only one channel. Instance identities still have to be assigned.

## 15 · The best validation epoch came before training ended

The left plot shows training and validation loss. The right plot follows validation Dice over the same thirteen epochs. The largest observed value is at epoch nine. We kept that checkpoint even though training loss continued to decrease. This choice used the validation data, which means the same data cannot give an independent estimate of model selection performance. We kept the original weights for the baseline comparisons and evaluated their predictions on the competition test images as a separate check.

## 16 · A single mask can turn into two predictions

Look at the bright region in the probability map. Near its center, the response weakens. After thresholding at one half, that weak link becomes a gap. The colors in the last panel denote two different connected components. The expert identified a single filament here. The better of the two individual overlaps is only zero point four six nine. It misses the matching threshold. This is a concrete reason for measuring instance quality alongside the foreground score.

## 17 · A small detection improved

The magnified observation uses a fixed display window to make this faint structure easier to see. Compare the two panels on the right. The neural prediction follows the broad lower part more closely. The local overlap increases from about zero point six eight to zero point seven two. The larger gain in the full-image Dice score also reflects fewer false detections elsewhere on the disk. This image had the largest increase in full-image Dice, so it illustrates a mechanism rather than a typical result.

## 18 · The opposite extreme is a complete miss

This is the image at the opposite end of that same ranking. Both magnified observations use the same display intensity range. The classical method covers part of the reference. The network produces three detections elsewhere and misses every pixel of this reference. The solid blue region marks the omission. These two examples explain why we use the entire validation set to estimate performance and inspect specific images to understand how errors happen.


## 19 · Calibration changes the result for the same network

Start with the first pair of rows. The network is exactly the same. We raise the probability threshold and discard components smaller than three hundred and fifty pixels. This removes over three thousand false detections across the annotation records, at a cost of thirty-two correct matches. Now look at the second pair. A different loss puts less weight on positive pixels. Its calibrated version reaches about zero point two eight on validation. The development set was used to tune both decisions, so we also ran each version on the official test images.

## 20 · What does the classifier actually change?

There are four decisions for each network width. The first two use a reference rule and a separately tuned rule. Focus on the shaded pair. Here we start from the same probability map, group nearby components, and allow regions as small as twenty pixels. A gradient boosting classifier uses twenty-two measurements, including shape and contrast, to decide which objects to keep. We checked every retained mask against its original candidate. The gain comes from changing the list of objects, with a measurable cost in missed matches. On the private test split, both start at zero point two zero. They reach zero point two eight and zero point two seven after selection.

## 21 · Grouping can restore a single filament

Follow the cyan reference in the first enlargement. The middle panel gives its two fragments different colors. On the right the lower threshold and grouping rule allow them to share an identity, and the selector retains that candidate. Its overlap rises from about zero point four two to zero point seven five. This comparison changes several settings together. The fixed candidate comparison on the previous slide was needed to isolate selection.

## 22 · Grouping can also erase a boundary

Here the two colors in the reference indicate two distinct objects. The middle prediction keeps them separate. In the last panel one identity covers both. Take a moment to compare the upper and lower structures. Neither now reaches the overlap required for a match with the combined prediction. Across the full disk, pixel Dice improved while panoptic quality fell. A small separation can matter more for the object count than the error in foreground area suggests.

## 23 · A filament disappears near the solar limb

Look near the edge of the disk. The marked crop is centered at about ninety-four percent of the estimated radius. The first enlargement shows a long reference filament. Green pixels in the middle panel show where the reference prediction overlaps it. In the final panel only blue remains at that location. The overall image score still increased. To determine whether this is a systematic effect we would need results stratified by radial position, accounting for size and contrast.

## 24 · A false detection removed by the pipeline

The yellow box leads to the lower right part of the disk. Look at the orange region in the center. The observer recorded no filament there, so all of these predicted pixels count as extra for that annotation. The region disappears on the right. False detections across this disk fell from twenty-one to nine. We chose the largest such drop to show where an improvement can arise. This example alone cannot establish how often the method succeeds.

## 25 · Recovering an interrupted experiment

Our next experiment asks whether the network can learn which neighboring pixels belong to the same filament. The first three training runs added a centerline target and then a connectivity loss. The fourth also supervised neighboring pixel pairs. We restored the saved optimizer and model after epoch three and repeated the unfinished fourth epoch before completing the fifth. The original checkpoint remains intact. To separate training from decoding, we passed the same final probability map through two different grouping rules.

## 26 · Learned links separate two neighboring structures

Look just below the middle of the magnified crop. There is a short filament on the left and a longer curved one on the right. Connected components treat the narrow bridge as evidence for a single object. The learned rule can refuse a connection between adjacent foreground pixels. In the last panel the two colors return. Both overlaps now exceed one half. Across all validation images this decoder improved the score on one hundred and nine and reduced it on twenty-nine.

## 27 · Joining endpoints recovers one thin structure

The reference in cyan makes a sharp turn. In the middle it appears in blue because no predicted pixels cover it after the area filter. On the right the endpoint rule links compatible fragments before that filter is applied. The combined object survives, with an overlap of about zero point six four. This is a selected success. The rule improved twelve images, harmed another twelve, and left the score unchanged on the remaining one hundred and twenty-one.

## 28 · Selection can reject a correct detection

Here is a failure from the same experiment. Look at the small reference and the green region in the middle. Before selection the overlap was about zero point seven seven. The scorer rejected the candidate, leaving only blue on the right. It learned from fourteen measurements using seventy calibration dates. We chose the cutoff on another thirty-five dates. On validation, we removed one thousand nine hundred and thirty-two false detections. We also lost one hundred and six correct matches.

## 29 · Selection improves PQ after grouping

Read the bars from top to bottom. Centerline supervision helped in this short schedule. Adding the topology loss reduced quality. The next two rows share the same trained weights. Learned links increased validation quality by about three hundredths, and endpoint reconnection barely changed the mean. The last bar shows the effect of selecting candidates. The test scores in the table were obtained separately by submitting predictions from each stage. The final private score of zero point two two ties the calibrated baseline. This short schedule limits what we can infer about longer training.

## 30 · Replaying the hybrid models on the test set

Read the private scores in the last column. The short five-epoch run used the full training partition. It scored zero point two eight. We also reproduced two experiments on saved report maps, then ran their models on the complete test set. The single member scored zero point three five and the dense average scored zero point three five. The search that considered component trees selected a dense average, so this score belongs to that choice. Both tie the original private high. The single member uses half as many dense tile evaluations as the pair.

## 31 · Test masks reveal disagreement without ground truth

This is a test observation. The green masks come directly from three submission files, decoded at the original resolution. Look for the curved structure at the same position in each crop. The detector and the hybrid system agree on part of it. The compact network has no corresponding prediction here. We chose a region of disagreement. Since the test annotations are unavailable, we cannot assign an error to any of these three systems at this location.

## 32 · Which improvements persist across observation dates?

Each dot is a change in average panoptic quality. For each of ten thousand resamples we drew dates with replacement, kept all images from each date together, and compared the two methods on exactly those images. Look at the second line. Its interval includes zero. The two bottom comparisons isolate candidate selection and both intervals are positive. These intervals describe variation across observed dates for fixed models. They do not capture uncertainty from retraining or repeated model selection.

## 33 · What do the earlier checkpoints tell us?

We also tested the smaller networks and the individual fine-tuning trials. Blue shows validation performance. Green shows the private score. On the left, all four trials use a threshold of one half without an area filter. The altered loss gives the highest score in this group. On the right, the first two networks have the same width. The output layer, training time and decision threshold changed during the sequence. Those changes prevent a clean estimate of the effect of width alone.

## 34 · Preserve the boundary and report the cost

The central result is that an improved foreground mask can still give a worse inventory of solar filaments. Learned connections can separate close objects, and selection removes many false detections. The cost is visible in small real filaments that disappear. For a new study I would reserve unseen dates before tuning and report the tradeoff separately by size and distance from the limb. I would repeat training with several seeds to learn which differences survive a change in initialization.

## 35 · References and reproducibility

The references on the left cover the observation archive and the segmentation methods. On the right are the competition, the scoring example, and the dissertation that informed the filters. The accompanying evidence index links the crops, experiment records, checkpoint identities, and official submissions to the figures you have seen. The research summary also distinguishes recovered experiments from the runs completed for this review. Thank you for your attention.

