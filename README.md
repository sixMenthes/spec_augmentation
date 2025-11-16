# Method

Our study aims to quantify the relative importance of local and global acoustic features in accent classification. As a dataset we augmented  [CommonVoice](https://commonvoice.mozilla.org/en) with  [Afrispeech](https://huggingface.co/datasets/intronhealth/afrispeech-200) to enhance the diversity of the speaker's origin and the accentual characteristics. Different versions of the dataset can be found in [dataset](./dataset). 

We localise formants 1 to 5 by means of the [Montreal Force Aligner](https://montreal-forced-aligner.readthedocs.io/en/latest/index.html). Code to order the dataset's directory and to extract the formants can be found in [formant_extraction](./formant_extraction). 

Finally, in our experiment we randomly augment the spectrograms by means of specAugment or we do targeted augmentation by means of formantMask, both functions can be found in the CNN's [dataloader](./CNN/dataloader.py). 

Statistical tests are [provided](./statistical_tests.py). 

# Results

At lower levels of
masking (10% to 20%), the accuracy difference
between the random and formant-based masking
was minimal. As the masking percentage increased
to 30%, 40%, and 50%, the performance dropped
similarly for all strategies, with no significant
advantage found for masking specific formants
(F1-F2 or F3-F5) at first glance.
This suggests that the model’s ability to rely on
formant-specific features may not be as critical
for classification as anticipated, and that global
features captured by the transformer might play a
larger role in accent classification.
