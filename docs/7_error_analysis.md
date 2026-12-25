# 7. Error analysis

Previous: [Results](6_results.md) · [Overview](../README.md) · Next: [Earlier work](8_earlier_work.md)

This chapter goes beyond the paper and looks at single words: what kind of mistakes are made, for which words, and in which verses. Numbers refer to Roman text unless stated otherwise.

## What kind of mistakes?

![Wrong words by type](../figures/errors_types.png)

*Each bar shows all wrong words of one system, divided by type of mistake. Counts for the BiLSTM models are averages of three runs.*

| Error | Meaning | BiLSTM | BiLSTM + Grammar | ByT5-Sanskrit |
|---|---|:---:|:---:|:---:|
| wrong place | The right number of marks, but at least one on the wrong unit | 672 | 829 | 1,151 |
| too many marks | More marks than the edition has | 3,343 | 1,197 | 102 |
| too few marks | Fewer marks than the edition has, but not zero | 93 | 115 | 148 |
| mark on unmarked word | The edition has no mark on this word | 2,179 | 547 | 505 |
| all marks missing | The edition has marks, the system wrote none | 461 | 550 | 637 |
| wrong mark | Right place, wrong kind of mark | 55 | 28 | 38 |
| letters changed | The system changed, dropped or added letters | 0 | 0 | 7 |
| **all wrong words** | | **6,802** | **3,266** | **2,588** |

- The letters-only BiLSTM writes too many marks. It often gives a word two accents, or accents a word that should have none. A Vedic word normally has only one accent, but nothing in the model enforces this.
- Grammar removes about half of the wrong words. The largest reductions are in *too many marks* and *mark on unmarked word*.
- ByT5-Sanskrit rarely writes too many marks on Roman text. Its most frequent mistake is a mark in the wrong place.

<details>
<summary>The same table for Devanagari</summary>

| Error | Meaning | BiLSTM | BiLSTM + Grammar | ByT5-Sanskrit |
|---|---|:---:|:---:|:---:|
| wrong place | The right number of marks, but at least one on the wrong unit | 1,758 | 1,392 | 1,262 |
| too many marks | More marks than the edition has | 2,824 | 1,922 | 1,213 |
| too few marks | Fewer marks than the edition has, but not zero | 2,077 | 1,760 | 1,206 |
| mark on unmarked word | The edition has no mark on this word | 743 | 364 | 357 |
| all marks missing | The edition has marks, the system wrote none | 488 | 396 | 369 |
| wrong mark | Right place, wrong kind of mark | 1,551 | 1,149 | 702 |
| letters changed | The system changed, dropped or added letters | 0 | 0 | 0 |
| **all wrong words** | | **9,441** | **6,983** | **5,109** |

</details>

## New words are the hard ones

![Accuracy for seen and unseen words](../figures/errors_seen_unseen.png)

*Each test word is grouped by what the training part contains. The number of words is in brackets.*

| Word form in training | Words | Word lookup | BiLSTM | BiLSTM + Grammar | ByT5-Sanskrit |
|---|:---:|:---:|:---:|:---:|:---:|
| seen, one accentuation | 17,517 | 97.1 | 90.7 | 96.8 | **97.5** |
| seen, several accentuations | 8,855 | 81.5 | 77.4 | 92.3 | **92.9** |
| never seen | 6,335 | 14.2 | 49.8 | 68.1 | **75.9** |

Words that always have the same accent are nearly solved. For words that occur with several accentuations, a system must use the context; grammar raises the BiLSTM from 77.4% to 92.3%. Words that were never seen remain the main source of errors for every system.

## Verbs and vocatives

These are the two groups whose accent depends on the sentence (see [Background](1_background.md)).

![Accuracy for verbs and vocatives](../figures/errors_verbs_vocatives.png)

*The number of words is in brackets. A verse has several lines, and a vocative at the beginning of any of them is accented. The last row is therefore only a part of the vocatives.*

An unaccented verb is the normal case in a main clause, and the good systems handle it well. Accented verbs, which stand mostly in subordinate clauses or at the beginning of a line, are harder: 70.1% for BiLSTM + Grammar and 76.6% for ByT5-Sanskrit.

On vocatives BiLSTM + Grammar is better than ByT5-Sanskrit in every group, because the corpus tells it directly that a word is a vocative. ByT5 has to guess this from the text.

## Parts of speech

![Accuracy for each part of speech](../figures/errors_part_of_speech.png)

*Each dot is one system. The number of test words is in brackets.*

Particles, conjunctions and prepositions are short, frequent words and are almost always right. Verbs and adjectives are the hardest. The last row shows words for which no grammar was found: here the grammar model (73.3%) is worse than the letters-only model (85.1%), because it has learned to rely on information that is missing.

## Verses that work and verses that fail

A [program](../analysis/select_examples.py) chose these verses by a fixed rule, which is stated above each group. No knowledge of Sanskrit is needed to read the tables: the first row is the correct text, and a word in **bold** differs from it in at least one mark. The BiLSTM rows come from the released models, that is, from one training run.

### Grammar repairs the verse

*Rule: every word right with BiLSTM + Grammar, and the most words wrong without grammar.*

| System | Wrong | Verse 5.81.5 |
|---|:---:|---|
| Edition | | utéśiṣe prasavásya tvám éka íd utá pūṣā́ bhavasi deva yā́mabhiḥ utédáṁ víśvam bhúvanaṁ ví rājasi śyāvā́śvas te savita stómam ānaśe |
| BiLSTM | 7 | **utéśíṣe** **prasávásya** tvám éka íd utá pūṣā́ **bhávasi** **devá** yā́mabhiḥ utédáṁ víśvam bhúvanaṁ ví rājasi **śyā́vā́śvas** **té** savita stómam **ānaśé** |
| BiLSTM + Grammar | 0 | utéśiṣe prasavásya tvám éka íd utá pūṣā́ bhavasi deva yā́mabhiḥ utédáṁ víśvam bhúvanaṁ ví rājasi śyāvā́śvas te savita stómam ānaśe |
| ByT5-Sanskrit | 0 | utéśiṣe prasavásya tvám éka íd utá pūṣā́ bhavasi deva yā́mabhiḥ utédáṁ víśvam bhúvanaṁ ví rājasi śyāvā́śvas te savita stómam ānaśe |

<details>
<summary>Two more verses</summary>

| System | Wrong | Verse 1.115.5 |
|---|:---:|---|
| Edition | | tán mitrásya váruṇasyābhicákṣe sū́ryo rūpáṁ kr̥ṇute dyór upásthe anantám anyád rúśad asya pā́jaḥ kr̥ṣṇám anyád dharítaḥ sám bharanti |
| BiLSTM | 6 | tán mitrásya **váruṇasyā́bhicákṣe** sū́ryo rūpáṁ kr̥ṇute dyór **upásthé** **ánantám** anyád **rúśád** **asyá** pā́jaḥ kr̥ṣṇám anyád **dhárítaḥ** sám bharanti |
| BiLSTM + Grammar | 0 | tán mitrásya váruṇasyābhicákṣe sū́ryo rūpáṁ kr̥ṇute dyór upásthe anantám anyád rúśad asya pā́jaḥ kr̥ṣṇám anyád dharítaḥ sám bharanti |
| ByT5-Sanskrit | 0 | tán mitrásya váruṇasyābhicákṣe sū́ryo rūpáṁ kr̥ṇute dyór upásthe anantám anyád rúśad asya pā́jaḥ kr̥ṣṇám anyád dharítaḥ sám bharanti |

| System | Wrong | Verse 7.8.3 |
|---|:---:|---|
| Edition | | káyā no agne ví vasaḥ suvr̥ktíṁ kā́m u svadhā́m r̥ṇavaḥ śasyámānaḥ kadā́ bhavema pátayaḥ sudatra rāyó vantā́ro duṣṭárasya sādhóḥ |
| BiLSTM | 6 | káyā no agne ví **vásaḥ** suvr̥ktíṁ kā́m u svadhā́m **r̥ṇávaḥ** śasyámānaḥ **kádā́** bhavema pátayaḥ **sudátra** **rā́yó** vantā́ro duṣṭárasya **sā́dhóḥ** |
| BiLSTM + Grammar | 0 | káyā no agne ví vasaḥ suvr̥ktíṁ kā́m u svadhā́m r̥ṇavaḥ śasyámānaḥ kadā́ bhavema pátayaḥ sudatra rāyó vantā́ro duṣṭárasya sādhóḥ |
| ByT5-Sanskrit | 2 | káyā no agne ví vasaḥ suvr̥ktíṁ kā́m u svadhā́m **r̥ṇávaḥ** śasyámānaḥ kadā́ bhavema pátayaḥ **sudátra** rāyó vantā́ro duṣṭárasya sādhóḥ |

</details>

In 5.81.5, *bhavasi* ("you are") and *deva* ("O god") must stay without accent, the first as the verb of a main clause and the second as a vocative. Without grammar the model accents both.

### ByT5-Sanskrit is right and BiLSTM + Grammar is not

*Rule: every word right with ByT5-Sanskrit, and the most words wrong with BiLSTM + Grammar.*

| System | Wrong | Verse 1.149.4 |
|---|:---:|---|
| Edition | | abhí dvijánmā trī́ rocanā́ni víśvā rájāṁsi śuśucānó asthāt hótā yájiṣṭho apā́ṁ sadhásthe |
| BiLSTM | 0 | abhí dvijánmā trī́ rocanā́ni víśvā rájāṁsi śuśucānó asthāt hótā yájiṣṭho apā́ṁ sadhásthe |
| BiLSTM + Grammar | 8 | abhí dvijánmā trī́ **rócanāni** **víśvā́** rájāṁsi **śuśucāno** **asthā́t** **hótā́** **yájiṣṭhó** **ápā́ṁ** **sadhasthe** |
| ByT5-Sanskrit | 0 | abhí dvijánmā trī́ rocanā́ni víśvā rájāṁsi śuśucānó asthāt hótā yájiṣṭho apā́ṁ sadhásthe |

<details>
<summary>Two more verses</summary>

| System | Wrong | Verse 1.139.3 |
|---|:---:|---|
| Edition | | yuvā́ṁ stómebhir devayánto aśvināśrāváyanta iva ślókam āyávo yuvā́ṁ havyā́bhy āā̀yávaḥ yuvór víśvā ádhi śríyaḥ pŕ̥kṣaś ca viśvavedasā pruṣāyánte vām paváyo hiraṇyáye ráthe dasrā hiraṇyáye |
| BiLSTM | 7 | yuvā́ṁ stómebhir devayánto **aśvínā́śrā́váyanta** iva ślókam āyávo yuvā́ṁ **hávyābhy** **āā̀yavaḥ** yuvór víśvā ádhi śríyaḥ **pŕ̥kṣáś** ca **víśvávedasā** **pruṣā́yánte** vām paváyo hiraṇyáye ráthe **dásrā** hiraṇyáye |
| BiLSTM + Grammar | 5 | yuvā́ṁ stómebhir devayánto **aśvināśrāváyánta** iva ślókam āyávo yuvā́ṁ **havyābhy** **āā̀yáváḥ** yuvór víśvā ádhi śríyaḥ **pŕ̥kṣáś** ca viśvavedasā pruṣāyánte vām paváyo hiraṇyáye ráthe **dásrā** hiraṇyáye |
| ByT5-Sanskrit | 0 | yuvā́ṁ stómebhir devayánto aśvināśrāváyanta iva ślókam āyávo yuvā́ṁ havyā́bhy āā̀yávaḥ yuvór víśvā ádhi śríyaḥ pŕ̥kṣaś ca viśvavedasā pruṣāyánte vām paváyo hiraṇyáye ráthe dasrā hiraṇyáye |

| System | Wrong | Verse 4.54.2 |
|---|:---:|---|
| Edition | | devébhyo hí prathamáṁ yajñíyebhyo 'mr̥tatváṁ suvási bhāgám uttamám ā́d íd dāmā́naṁ savitar vy ūā̀rṇuṣe 'nūcīnā́ jīvitā́ mā́nuṣebhyaḥ |
| BiLSTM | 2 | devébhyo hí prathamáṁ **yajñíyébhyo** 'mr̥tatváṁ suvási bhāgám uttamám ā́d íd dāmā́naṁ savitar vy **ūā̀rṇuṣé** 'nūcīnā́ jīvitā́ mā́nuṣebhyaḥ |
| BiLSTM + Grammar | 5 | devébhyo hí prathamáṁ **yajñíyébhyó** **'mr̥tatvaṁ** **suvasi** bhāgám uttamám ā́d íd **dā́mā́naṁ** savitar vy ūā̀rṇuṣe 'nūcīnā́ **jīvítā** mā́nuṣebhyaḥ |
| ByT5-Sanskrit | 0 | devébhyo hí prathamáṁ yajñíyebhyo 'mr̥tatváṁ suvási bhāgám uttamám ā́d íd dāmā́naṁ savitar vy ūā̀rṇuṣe 'nūcīnā́ jīvitā́ mā́nuṣebhyaḥ |

</details>

In verse 1.149.4 no grammar was found for 11 of the 12 words, and the remaining word was paired with a wrong word of the corpus. The model with grammar relies on this information and makes 8 mistakes. The letters-only model does not need it and makes none.

### BiLSTM + Grammar is right and ByT5-Sanskrit is not

*Rule: every word right with BiLSTM + Grammar, and the most words wrong with ByT5-Sanskrit.*

| System | Wrong | Verse 1.185.11 |
|---|:---:|---|
| Edition | | idáṁ dyāvāpr̥thivī satyám astu pítar mā́tar yád ihópabruvé vām bhūtáṁ devā́nām avamé ávobhir vidyā́meṣáṁ vr̥jánaṁ jīrádānum |
| BiLSTM | 5 | idáṁ **dyā́vāpr̥thivī́** satyám astu **pitár** **mātár** yád **ihópábrúvé** vām bhūtáṁ devā́nām **ávamé** ávobhir vidyā́meṣáṁ vr̥jánaṁ jīrádānum |
| BiLSTM + Grammar | 0 | idáṁ dyāvāpr̥thivī satyám astu pítar mā́tar yád ihópabruvé vām bhūtáṁ devā́nām avamé ávobhir vidyā́meṣáṁ vr̥jánaṁ jīrádānum |
| ByT5-Sanskrit | 4 | idáṁ **dyāvāpr̥thivī́** satyám astu **pitar** **mātar** yád **ihópabruve** vām bhūtáṁ devā́nām avamé ávobhir vidyā́meṣáṁ vr̥jánaṁ jīrádānum |

<details>
<summary>Two more verses</summary>

| System | Wrong | Verse 4.55.5 |
|---|:---:|---|
| Edition | | ā́ párvatasya marútām ávāṁsi devásya trātúr avri bhágasya pā́t pátir jányād áṁhaso no mitró mitríyād utá na uruṣyet |
| BiLSTM | 3 | ā́ párvatasya marútām ávāṁsi devásya **trā́túr** **ávri** bhágasya pā́t pátir jányād áṁhaso no mitró mitríyād utá na **uruṣyét** |
| BiLSTM + Grammar | 0 | ā́ párvatasya marútām ávāṁsi devásya trātúr avri bhágasya pā́t pátir jányād áṁhaso no mitró mitríyād utá na uruṣyet |
| ByT5-Sanskrit | 4 | ā́ párvatasya marútām **avāṁsi** devásya trātúr **ávri** bhágasya **pāt** pátir **janyād** áṁhaso no mitró mitríyād utá na uruṣyet |

| System | Wrong | Verse 8.68.2 |
|---|:---:|---|
| Edition | | túviśuṣma túvikrato śácīvo víśvayā mate ā́ paprātha mahitvanā́ |
| BiLSTM | 4 | **tuviśúṣma** túvikrato śácīvo **víśváyā** **maté** ā́ **paprā́tha** mahitvanā́ |
| BiLSTM + Grammar | 0 | túviśuṣma túvikrato śácīvo víśvayā mate ā́ paprātha mahitvanā́ |
| ByT5-Sanskrit | 4 | **tuviśúṣma** **tuvikrato** **śacīvo** víśvayā **maté** ā́ paprātha mahitvanā́ |

</details>

In 1.185.11, *pítar* ("O father") and *mā́tar* ("O mother") are accented vocatives. In 8.68.2 the first three words are all vocatives that address the god Indra.

### Both fail

*Rule: the most words that both BiLSTM + Grammar and ByT5-Sanskrit get wrong.*

| System | Wrong | Verse 4.40.2 |
|---|:---:|---|
| Edition | | sátvā bhariṣó gaviṣó duvanyasác chravasyā́d iṣá uṣásas turaṇyasát satyó dravó dravaráḥ pataṁgaró dadhikrā́véṣam ū́rjaṁ svàr janat |
| BiLSTM | 10 | sátvā **bháriṣo** **gavíṣo** **duvanyàsac** **chrávásyā́d** **íṣá** uṣásas **túraṇyasát** satyó **drávo** **drávaráḥ** **pataṁgáró** **dadhikrā́veṣám** ū́rjaṁ svàr janat |
| BiLSTM + Grammar | 8 | sátvā **bharíṣo** gaviṣó **duvanyàsac** **chrávasyād** **íṣa** uṣásas turaṇyasát satyó **drávo** **draváraḥ** **pataṁgáro** **dadhikrā́veṣam** ū́rjaṁ svàr janat |
| ByT5-Sanskrit | 7 | sátvā **bharíṣo** **gavíṣo** **duvanyasac** chravasyā́d **íṣa** uṣásas **turaṇyasat** satyó **drávo** dravaráḥ pataṁgaró **dadhikrā́veṣam** ū́rjaṁ svàr janat |

<details>
<summary>Two more verses</summary>

| System | Wrong | Verse 8.4.2 |
|---|:---:|---|
| Edition | | yád vā rúme rúśame śyā́vake kŕ̥pa índra mādáyase sácā káṇvāsas tvā bráhmabhi stómavāhasa índrā́ yachanty ā́ gahi |
| BiLSTM | 7 | yád vā **rumé** **ruśame** **śyā́vaké** **kŕ̥pá** **indra** mādáyase sácā káṇvāsas tvā bráhmabhi **stómavāhása** índrā́ **yáchanty** ā́ gahi |
| BiLSTM + Grammar | 5 | yád vā **rumé** **ruśáme** **śyāváke** **kŕ̥pá** **indra** mādáyase sácā káṇvāsas tvā bráhmabhi stómavāhasa índrā́ yachanty ā́ gahi |
| ByT5-Sanskrit | 7 | yád vā **rumé** **ruśáme** **śyāvaké** **kr̥pá** **indra** mādáyase sácā káṇvāsas tvā **bráhmabhí** stómavāhasa **indrā́** yachanty ā́ gahi |

| System | Wrong | Verse 10.77.1 |
|---|:---:|---|
| Edition | | abhraprúṣo ná vācā́ pruṣā vásu havíṣmanto ná yajñā́ vijānúṣaḥ sumā́rutaṁ ná brahmā́ṇam arháse gaṇám astoṣy eṣāṁ ná śobháse |
| BiLSTM | 8 | **ábhraprúṣo** ná **vā́cā́** **pruṣā́** vásu havíṣmanto ná yajñā́ **vijā́núṣaḥ** **súmā́rutáṁ** ná brahmā́ṇam **árháse** gaṇám **ástoṣy** eṣāṁ ná **śóbhase** |
| BiLSTM + Grammar | 6 | abhraprúṣo ná vācā́ **prúṣā́** vásu havíṣmanto ná yajñā́ **vijānuṣaḥ** **súmārutaṁ** ná brahmā́ṇam **arhase** gaṇám **ástoṣy** eṣāṁ ná **śóbháse** |
| ByT5-Sanskrit | 5 | abhraprúṣo ná vācā́ **prúṣā** vásu havíṣmanto ná yajñā́ **víjānuṣaḥ** sumā́rutaṁ ná brahmā́ṇam **arhase** gaṇám **ástoṣy** eṣāṁ ná **śobhase** |

</details>

In verse 4.40.2, 8 of the 16 word forms never occur in the training part. 8.4.2 lists personal names. In neither case do the training verses help.

The predictions of all systems for all test verses are in [`results/predictions/`](../results/predictions).

Previous: [Results](6_results.md) · [Overview](../README.md) · Next: [Earlier work](8_earlier_work.md)
