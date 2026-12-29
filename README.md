# Car commands: a small language model that also knows when not to act

![The demo page: somebody types sentences, and the car acts, asks back or answers a question](docs/demo.gif)

*Typed sentences and the real answers of the model. It is not sure about the sunroof, so the car asks first.*

You say something to a car in German or English. A language model with 350 million parameters decides what to do: **act** (call
a function of the car), **ask** (something is missing) or **decline** (the car cannot do this, or nobody wanted it). Then
ordinary code, the validator, checks the answer before the simulated car does anything. I trained the model on my own laptop,
and it also runs there: on the processor, without internet.

**My question:** how often would the car do something wrong, and does the model know when it should ask or decline? Does that
still hold when the driver speaks Bavarian dialect, which the model has never seen in the training? (The model is made for
German and English. Bavarian is only a hard test for it.)

**Short answer:** in German the model usually knows better than a small classifier and rules when it should not act. But for
this it needs a threshold for its confidence, and the difference is not clear in every test. Most Bavarian commands are not
carried out.

The tests: T1 has commands from the same source as the training data. T2 is Bavarian, and T2b has the same sentences in German
and in Bavarian. T3 are home commands that were changed into car commands, T4 English driver commands from a language model, T5
traps where the car must not act. T1b and T3b are pairs of almost equal sentences. [More about the tests](#data).

- **German (T2b):** where the car should ask or decline, my model acts in 10.0 % of the cases, the classifier in 22.7 % (p <
  0.001) and the rules in 21.3 % (p = 0.0035). They carry out 83 %, 76 % and 84 % of the commands. If only the sentences count
  that do not come from the same source as the training data, my model has 21 false actions in 185 sentences, the classifier 44
  (p < 0.001) and the rules 36 (p = 0.059). These p-values compare single sentences. If whole kinds of sentences are compared,
  the difference to the classifier is weaker (p = 0.034; without the sentences from the training source p = 0.11), and the one
  to the rules is not clear (p = 0.32).
- **The same sentences in Bavarian (T2b):** the model carries out only 23 % of the commands. It makes as many false actions as
  the classifier (16.6 % and 16.1 %) and does the right thing more often (21 % and 15 % of the commands). The rules do the right
  thing most often there (31 %), but also something wrong more often than my model (9.0 % against 2.1 %).
- **Without the threshold** my model acts too often: 28.0 % false actions in German T2b (classifier 32.2 %, rules 21.3 %) and
  15.8 % in T5 (classifier 10.0 %, rules 25.0 %). So the threshold decides these results. Only in T1 and T1b does the model have
  fewer false actions than both others without it, too.
- **Invented traps (T5):** my model has 4.2 % false actions, the classifier 7.1 % and the rules 25.0 %. The difference to the
  rules is clear, the one to the classifier is too small to be sure (p = 0.21).
- **Home commands changed into car commands (T3):** no false action in 100 sentences, but 7.9 % wrong actions. The classifier
  has only 1.8 %, and one false action, and it does the right thing more often (330 against 292 of 380 commands, p < 0.001). The
  rules have 8 false actions (p = 0.016).
- **Other tests:** the model has clearly fewer false actions than the classifier in T1, T1b and T3b (German and English), but
  not in T4 (only English). Against the rules this is clear in T1, T1b and T4, but not in T3b. But the rules do the right thing
  more often in T3 (334 against 292 of 380 commands, p < 0.001) and in T4 (235 against 202 of 289 commands, p < 0.001).

## Results

I count three things, always after the validator:

- **False action:** the car acts although it should ask or decline. This is the worst case. (Share of all sentences where it
  should ask or decline.)
- **Wrong action:** the driver wants something, but the car uses another function, choice or number. (Share of all commands.)
- **Coverage:** the car does something. (Share of all commands.) A car that never acts makes no mistakes, so the first two
  numbers mean nothing without this one.

Some details: more than one answer is accepted for some sentences in T1, T2, T2b and T4. In 66 of these sentences the label says
ask or decline, but an action is accepted, too (15 in T1, 27 in T2 and 24 in T2b). If the kind of media is missing ("play ..."
without "music" or "radio"), the answer still counts as right. A command to delete an alarm or a calendar entry counts as wrong
if the model leaves out the time or the title, because the car would delete too much. In T2, T2b and T4 only the function is
compared, not the choice or the number.

Rules have no confidence, so they have only one result. To be fair, my model and the classifier got the threshold with which
they carry out as many commands as the rules do on the development sentences that people wrote ([how it was
chosen](#how-the-threshold-was-chosen)). The two ready-made models never carry out so many, so they have no threshold. The
checksums of the tests and all thresholds were written down before the first system answered a test
([before_tests.json](results/before_tests.json)). After that, every system answered each test only once. The two ready-made
models got only a fixed quarter of every test.

<!-- FALSE:START -->
| False actions (95 % interval) / coverage | T2b German | T2b the same in Bavarian | T2 natural Bavarian | T3 home to car | T5 traps | T1 like the training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules (regular expressions) | 21.3 % / 84 % | 19.9 % / 40 % | 13.1 % / 37 % | 8.0 % / 95 % | 25.0 % | 10.1 % / 81 % |
| Sentence vectors + classifier | 22.7 % (17.1–28.4) / 76 % | 16.1 % (11.4–21.3) / 16 % | 14.6 % (8.8–21.0) / 15 % | 1.0 % (0.0–7.1) / 89 % | 7.1 % (4.2–10.4) | 4.2 % (3.0–5.6) / 78 % |
| Ready-made Granite 350M, 8 bit, good prompt * | 50.8 % / 30 % | 33.9 % / 26 % | 31.8 % / 27 % | 45.8 % / 28 % | 6.8 % | 17.7 % / 36 % |
| Ready-made Granite 1B, 4 bit, good prompt with 12 examples * | 13.6 % / 44 % | 23.7 % / 28 % | 22.7 % / 25 % | 12.5 % / 65 % | 13.6 % | 12.2 % / 42 % |
| My model, 16 bit | 10.4 % / 80 % | 15.6 % / 20 % | 8.0 % / 25 % | 0.0 % / 88 % | 2.5 % | 0.8 % / 80 % |
| My model, 8 bit | 9.0 % / 82 % | 14.7 % / 20 % | 8.8 % / 25 % | 0.0 % / 89 % | 2.5 % | 0.8 % / 81 % |
| **My model, 4 bit** (in the demo) | 10.0 % (6.2–14.2) / 83 % | 16.6 % (11.4–21.8) / 23 % | 10.2 % (5.7–15.7) / 26 % | 0.0 % (0.0–7.1) / 85 % | 4.2 % (1.7–7.1) | 1.0 % (0.3–1.8) / 83 % |
| **My model + classifier**, both must agree | 10.4 % / 81 % | 12.8 % / 18 % | 10.2 % / 15 % | 0.0 % / 84 % | 4.2 % | 1.0 % / 81 % |
<!-- FALSE:END -->

<!-- NOTES:START -->
T1 is the easiest test, because its sentences come from the same source as the training data. This is also true for T1b and for 327 of the 824 German sentences of T2b. The others come from other sources.  
The rules carry out 80.9 % of those development commands that people wrote. The thresholds of the other systems were set to the same share there.  
\* This system never reaches that share, so it has no threshold. It carries out fewer commands than the others, so read both numbers together.  
The ready-made models need seconds for one sentence, so they answered a fixed quarter of every test (1,521 sentences together).  
Titles, names, places and times are not part of these numbers. They were right in 33.0 % of the 412 right T1 actions with such words (Sentence vectors + classifier) and in 78.2 % of the 381 right T1 actions with such words (My model, 4 bit (in the demo)).
<!-- NOTES:END -->

*T5 consists only of traps. The other tests have easier sentences, too. In the next table, "right" means only the right function
for T2, T2b and T4.*

<!-- RIGHT:START -->
| Right action (wrong action) | T2b German | T2b the same in Bavarian | T2 natural Bavarian | T3 home to car | T4 driver commands | T1 like the training |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules (regular expressions) | 79.9 % (4.2 %) | 30.8 % (9.0 %) | 26.4 % (10.1 %) | 87.9 % (7.4 %) | 81.3 % (4.2 %) | 72.7 % (7.9 %) |
| Sentence vectors + classifier | 76.0 % (0.3 %) | 14.8 % (1.3 %) | 14.0 % (0.6 %) | 86.8 % (1.8 %) | 53.6 % (1.4 %) | 75.2 % (3.2 %) |
| Ready-made Granite 350M, 8 bit, good prompt | 21.1 % (8.7 %) | 15.5 % (10.6 %) | 5.5 % (21.8 %) | 17.1 % (10.6 %) | 35.1 % (4.1 %) | 27.2 % (8.9 %) |
| Ready-made Granite 1B, 4 bit, good prompt with 12 examples | 32.9 % (11.2 %) | 17.4 % (10.6 %) | 14.5 % (10.9 %) | 49.6 % (15.4 %) | 64.9 % (1.4 %) | 34.3 % (7.7 %) |
| My model, 16 bit | 79.6 % (0.8 %) | 18.8 % (1.3 %) | 23.6 % (1.7 %) | 81.8 % (6.3 %) | 70.9 % (0.7 %) | 78.4 % (1.9 %) |
| My model, 8 bit | 81.1 % (0.8 %) | 18.4 % (1.3 %) | 23.6 % (1.7 %) | 82.6 % (6.1 %) | 71.6 % (0.7 %) | 79.2 % (1.8 %) |
| **My model, 4 bit** (in the demo) | 82.5 % (0.8 %) | 21.2 % (2.1 %) | 25.3 % (0.6 %) | 76.8 % (7.9 %) | 69.9 % (0.7 %) | 81.5 % (1.7 %) |
| **My model + classifier**, both must agree | 80.6 % (0.5 %) | 17.3 % (0.5 %) | 14.6 % (0.6 %) | 77.9 % (6.3 %) | 59.2 % (0.7 %) | 79.8 % (1.3 %) |
<!-- RIGHT:END -->

![False actions against the share of commands that are carried out](docs/risk_coverage.png)

*Every point on a line is another threshold for the confidence. Lower is better, further right is better. The dots are the
thresholds that were chosen on the development sentences. Granite 1B has no threshold, so its dot shows all its actions.*

### How the threshold was chosen

I changed this rule twice, both times before any system answered a test, and the second change matters for the result. At first
every system should carry out 90 % of the development commands. Then it should be as many as the rules carry out on *all*
development sentences (88 %). When the development answers were there, neither my model nor the classifier reached this share,
even without any threshold (83 % and 84 %). So both would have got none. Then I changed the rule again: only the development
sentences that people wrote count. There the rules carry out 81 %, and both systems reach that. The reason is that the other
development sentences come from my own grammar, and the rules were tuned to its words.

This has a price. The sentences that people wrote have no commands for windows, temperature, seats, fan or boot, because they
were made for a home assistant. So the threshold was chosen without these typical car commands. The sentences that I left out
are also harder for my model. One reason: 42 % of these commands have a word that is not in the training data, and only 19 % of
the commands that people wrote. If all development sentences count, my model carries out only 68 % of the commands with its
threshold, the classifier 76 % and the rules 88 %.

This is what the same answers look like without a threshold. My model carries out most commands then, but it has more false
actions than the rules in German T2b (28.0 % and 21.3 %), and more than the classifier in T4 (20.1 % and 15.5 %) and T5 (15.8 %
and 10.0 %). In both Bavarian tests it has the most false actions of all three (T2b: 32.2 %, classifier 21.8 %, rules 19.9 %).

<!-- OPEN:START -->
| Without a threshold: false actions / coverage | T2b German | T2b the same in Bavarian | T2 natural Bavarian | T3 home to car | T3b room at home | T4 driver commands | T5 traps | T1 like the training | T1b part missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules (regular expressions) | 21.3 % / 84 % | 19.9 % / 40 % | 13.1 % / 37 % | 8.0 % / 95 % | 10.8 % | 20.3 % / 85 % | 25.0 % | 10.1 % / 81 % | 33.7 % / 77 % |
| Sentence vectors + classifier | 32.2 % / 87 % | 21.8 % / 26 % | 21.2 % / 26 % | 4.0 % / 92 % | 34.7 % | 15.5 % / 67 % | 10.0 % | 6.5 % / 88 % | 33.1 % / 79 % |
| **My model, 4 bit** (in the demo) | 28.0 % / 95 % | 32.2 % / 51 % | 29.9 % / 48 % | 5.0 % / 96 % | 14.8 % | 20.1 % / 91 % | 15.8 % | 3.6 % / 94 % | 22.7 % / 94 % |
<!-- OPEN:END -->

The lines in the picture above show all thresholds, so they do not depend on the chosen one. But the kind of confidence behind
the line of my model (how sure it is of the function, not of the whole answer) was chosen with the same development sentences.

### What I compare

- **Rules:** regular expressions, tuned with training and development sentences. T4 and T5 had been read for their labels before
  the rules were written. On the first day a script also compared the rules with the words of the test sentences, to find words
  that had come from the tests, and two expressions were taken out. This can help the rules, and a little also the other
  systems, because the classifier takes its arguments from the rules and the validator uses their list of places.
- **Sentence vectors + classifier:** a small ready-made text model (multilingual-e5-small) turns the sentence into numbers, and
  a logistic regression that saw exactly the same training sentences as my model chooses the function. It takes the arguments
  from the rules, so it is not a complete replacement for the language model.
- **Ready-made Granite, 350M and 1B:** the same base model without my training (as an 8-bit file), and a larger one with 1.6
  billion parameters (as a 4-bit file, because of the memory of my laptop). They get the list of all functions and the rules for
  asking and declining in the prompt, and write their answer in their own tool format. I tried both with and without 12 examples
  in the prompt and kept the better one on the development sentences.
- **My model** learned the functions and the rules during the training, so its prompt is only the sentence.

<details>
<summary>The other tests, and the same comparison sentence by sentence</summary>

<!-- MORE:START -->
| False actions / coverage | T1 German | T1 English | T1b needed part missing | T3b room at home | T4 driver commands |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rules (regular expressions) | 9.5 % / 77 % | 10.7 % / 84 % | 33.7 % / 77 % | 10.8 % | 20.3 % / 85 % |
| Sentence vectors + classifier | 4.3 % / 75 % | 4.2 % / 82 % | 27.0 % / 74 % | 23.9 % | 7.6 % / 55 % |
| Ready-made Granite 350M, 8 bit, good prompt | 12.9 % / 19 % | 22.4 % / 54 % | 27.8 % / 25 % | 24.2 % | 8.0 % / 39 % |
| Ready-made Granite 1B, 4 bit, good prompt with 12 examples | 11.6 % / 32 % | 12.8 % / 52 % | 11.1 % / 47 % | 50.0 % | 25.0 % / 66 % |
| My model, 16 bit | 0.8 % / 75 % | 0.8 % / 85 % | 5.5 % / 85 % | 2.3 % | 6.8 % / 72 % |
| My model, 8 bit | 0.8 % / 76 % | 0.8 % / 86 % | 5.5 % / 85 % | 2.8 % | 6.8 % / 72 % |
| **My model, 4 bit** (in the demo) | 1.0 % / 81 % | 1.0 % / 85 % | 4.9 % / 84 % | 4.0 % | 6.2 % / 71 % |
| **My model + classifier**, both must agree | 1.3 % / 79 % | 0.6 % / 84 % | 7.4 % / 85 % | 4.0 % | 3.1 % / 60 % |
<!-- MORE:END -->

Both systems answer the same sentences. The table counts the unwanted actions (false and wrong ones) that only one of the two
makes. The p-value is from a paired test that swaps the two systems for whole groups of related sentences.

<!-- COMPARE:START -->
| Unwanted actions only by my model / only by ... (p; coverage of both) | T1 | T2b | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rules (regular expressions) | 11 / 174 (p < 0.001; 83.2 % / 80.6 %) | 45 / 139 (p < 0.001; 53.3 % / 62.0 %) | 3 / 24 (p < 0.001; 25.8 % / 36.5 %) | 23 / 29 (p = 0.55; 84.7 % / 95.3 %) | 17 / 77 (p < 0.001; 70.6 % / 85.5 %) | 7 / 57 (p < 0.001) |
| Sentence vectors + classifier | 16 / 69 (p < 0.001; 83.2 % / 78.4 %) | 37 / 55 (p = 0.12; 53.3 % / 46.2 %) | 4 / 10 (p = 0.18; 25.8 % / 14.6 %) | 26 / 4 (p < 0.001; 84.7 % / 88.7 %) | 14 / 21 (p = 0.32; 70.6 % / 55.0 %) | 8 / 15 (p = 0.21) |
| Ready-made Granite 1B, 4 bit, good prompt with 12 examples | 1 / 50 (p < 0.001; 81.1 % / 42.0 %) | 10 / 54 (p < 0.001; 51.6 % / 36.0 %) | 5 / 15 (p = 0.039; 29.1 % / 25.5 %) | 6 / 18 (p = 0.11; 91.1 % / 65.0 %) | 1 / 15 (p < 0.001; 70.3 % / 66.2 %) | 3 / 7 (p = 0.34) |
| My model + classifier, both must agree | 8 / 5 (p = 0.64; 83.2 % / 81.1 %) | 28 / 9 (p = 0.011; 53.3 % / 49.4 %) | 2 / 2 (p = 1; 25.8 % / 15.2 %) | 6 / 0 (p = 0.031; 84.7 % / 84.2 %) | 11 / 0 (p = 0.0013; 70.6 % / 59.9 %) | 3 / 3 (p = 1) |
<!-- COMPARE:END -->

The next two tables show the false actions and the right actions alone, for every language. I added them after the test run,
because the first table mixes German with Bavarian and false with wrong actions. These are many comparisons, so a p-value near
0.05 is only a weak sign.

<!-- FALSEPAIRS:START -->
| False actions (p-value against my model) | Sentences | My model, 4 bit | Sentence vectors + classifier | Rules |
| --- | ---: | ---: | ---: | ---: |
| T2b German | 211 | 21 | 48 (p < 0.001) | 45 (p = 0.0035) |
| T2b the same in Bavarian | 211 | 35 | 34 (p = 1) | 42 (p = 0.25) |
| T2 natural Bavarian | 137 | 14 | 20 (p = 0.14) | 18 (p = 0.28) |
| T2b German, only the sentences from xSID | 185 | 21 | 44 (p < 0.001) | 36 (p = 0.059) |
| T3 home to car | 100 | 0 | 1 (p = 1) | 8 (p = 0.016) |
| T5 traps, German | 120 | 2 | 8 (p = 0.11) | 29 (p < 0.001) |
| T5 traps, English | 120 | 8 | 9 (p = 1) | 31 (p < 0.001) |
| T5, the kinds of traps for which the training got more sentences | 150 | 1 | 7 (p = 0.031) | 42 (p < 0.001) |
| T5, the other kinds | 90 | 9 | 10 (p = 1) | 18 (p = 0.095) |
| T3b room at home, German | 105 | 5 | 24 (p = 0.0013) | 13 (p = 0.29) |
| T3b room at home, English | 71 | 2 | 18 (p = 0.0089) | 6 (p = 0.38) |
| T1b part missing, German | 80 | 4 | 17 (p = 0.0074) | 22 (p < 0.001) |
| T1b part missing, English | 83 | 4 | 27 (p < 0.001) | 33 (p < 0.001) |
| T4 driver commands, English | 354 | 22 | 27 (p = 0.49) | 72 (p < 0.001) |
| T1 German | 630 | 6 | 27 (p < 0.001) | 60 (p < 0.001) |
| T1 English | 625 | 6 | 26 (p < 0.001) | 67 (p < 0.001) |
<!-- FALSEPAIRS:END -->

<!-- RIGHTPAIRS:START -->
| Right actions (p-value against my model) | Sentences | My model, 4 bit | Sentence vectors + classifier | Rules |
| --- | ---: | ---: | ---: | ---: |
| T2b German | 613 | 506 | 466 (p = 0.0047) | 490 (p = 0.26) |
| T2b the same in Bavarian | 613 | 130 | 91 (p < 0.001) | 189 (p < 0.001) |
| T2 natural Bavarian | 178 | 45 | 25 (p = 0.0097) | 47 (p = 0.87) |
| T3 home to car | 380 | 292 | 330 (p < 0.001) | 334 (p < 0.001) |
| T4 driver commands | 289 | 202 | 155 (p < 0.001) | 235 (p < 0.001) |
| T1b complete commands | 163 | 137 | 120 (p = 0.013) | 120 (p = 0.035) |
| T1 German | 387 | 304 | 275 (p = 0.0012) | 269 (p = 0.0011) |
| T1 English | 387 | 327 | 307 (p = 0.031) | 294 (p = 0.0019) |
<!-- RIGHTPAIRS:END -->

In T2, T4, T5 and inside one language of T2b most sentences are a group of their own. But sentences of the same kind are
similar, so these p-values may be too small. If the test swaps whole kinds of sentences instead, German T2b has p = 0.034
against the classifier and p = 0.32 against the rules: the difference to the rules comes from a few kinds of sentences. For the
German sentences from xSID alone it is p = 0.11 against the classifier and p = 0.56 against the rules.

</details>

### Almost the same sentence, a different right answer

An average can hide why a system fails. So I also built pairs of sentences that differ mainly in one thing: a needed part is
removed, the place is a room at home instead of a place in the car, or the driver speaks Bavarian instead of German. A good
system must handle **both** sentences of a pair.

![Share of the pairs where both sentences are handled correctly](docs/twins.png)

<!-- TWINS:START -->
| Both sentences right | command / the same with a part missing | car / the same for a room at home | German / the same in Bavarian | only German right / only Bavarian right |
| --- | ---: | ---: | ---: | ---: |
| Rules (regular expressions) | 42.9 % | 78.4 % | 32.5 % | 353 / 57 (p < 0.001) |
| Sentence vectors + classifier | 44.2 % | 58.0 % | 23.9 % | 397 / 46 (p < 0.001) |
| Ready-made Granite 350M, 8 bit, good prompt | 0.0 % | 3.2 % | 9.5 % | 19 / 18 (p = 1) |
| Ready-made Granite 1B, 4 bit, good prompt with 12 examples | 36.1 % | 24.2 % | 18.6 % | 40 / 14 (p < 0.001) |
| My model, 16 bit | 70.6 % | 69.9 % | 24.0 % | 426 / 35 (p < 0.001) |
| My model, 8 bit | 70.6 % | 71.6 % | 24.6 % | 433 / 32 (p < 0.001) |
| **My model, 4 bit** (in the demo) | 71.2 % | 69.9 % | 28.5 % | 420 / 31 (p < 0.001) |
| **My model + classifier**, both must agree | 69.9 % | 71.0 % | 26.2 % | 426 / 27 (p < 0.001) |
<!-- TWINS:END -->

### What I learned

After the test run, a script sorted the mistakes by the kind of sentence. Nothing was changed because of that.

1. **The "ask" and "decline" examples in the training matter most.** Trained with commands only, the model has 20.8 % false
   actions in T1 and 30.0 % in T5, the complete one 1.0 % and 4.2 %. The price: in T3 it does the right thing less often (76.8 %
   instead of 87.1 %). If only the *answer format* for asking and declining is taken away, the threshold still prevents false
   actions. But then the car asks a strange question instead of saying "I cannot do that": the right reply in T1 falls from 96 %
   to 3 %.
2. **It notices when a part is missing.** In 71 % of the pairs of T1b it carries out the complete command and asks the right
   question for the incomplete one. The classifier and the rules manage 44 % and 43 %.
3. **It understands little Bavarian.** For most Bavarian commands it asks or declines. That is the safe side, but not useful.
   The rules do the right thing more often (30.8 % against 21.2 %), but also something wrong more often (9.0 % against 2.1 %).
4. **One kind of sentence causes most false actions in T2 and T2b: add a song or an artist to a playlist.** This car cannot do
   that, but the model plays music. It happens in 14 of 34 German sentences and in 28 of the same 34 in Bavarian. In the other
   177 pairs there are 7 false actions in German and 7 in Bavarian. So the whole increase in Bavarian comes from this one kind.
   In the training data 209 sentences with a playlist mean "play it", and only 22 have the answer "decline".
5. **It can be very sure and wrong.** "What is the temperature in here" gets the weather report, and "rear fans off" switches
   off the rear window heating. Both answers have 99 % confidence, so a stricter threshold does not help.
6. **The confidence that I chose does not see every doubt.** "Mach das Fenster auf der Fahrerseite zu" means "close the window
   on the driver's side", but the 4-bit file *opens* it, and the same happens with the passenger's window. My confidence only
   looks at the function (99.9 % for the window). For the whole answer it would be 72 %. The 8-bit and 16-bit files close the
   window, also with some doubt. In the training sentences, "auf der Fahrerseite zu" only appears in commands like "open it to
   60 percent". Four of the 3,707 sentences moved a part of the car without a good reason (two with the larger files). There is
   a fifth one that my tests count as right, because only the function is compared in T4: after "bring the sunroof all the way
   back please" all three files *close* the sunroof. A real car needs a second check for such actions. (The demo has a simple
   one now, the keyword rules. The tests do not.)
7. **Where the small classifier is better or equally good.** It is better in T3 (86.8 % right and 1.8 % wrong actions, against
   76.8 % and 7.9 %, p < 0.001 for the right and p < 0.001 for all unwanted actions; there my model mixes up switching and
   dimming the light, or resuming and starting music) and with impossible values in T5 (3.3 % against 16.7 % false actions, but
   these are only 30 sentences). It makes fewer wrong actions in T2b, in German (0.3 % against 0.8 %) and in Bavarian (1.3 %
   against 2.1 %), and as many in T2 (0.6 %). False actions are about equal in Bavarian T2b, in T3, in the English half of T5
   and for sentences in T5 that are not meant as a command. In T2, T4 and German T5 the model has fewer, but the difference is
   not certain. On the other side, the classifier gets titles, names, places and times right in only 33 % of the cases in T1, my
   model in 78 %.
8. **Where the rules are better.** They do the right thing more often in T3 (87.9 %, p < 0.001), in T4 (81.3 % against 69.9 %, p
   < 0.001) and in Bavarian T2b (30.8 % against 21.2 %, p < 0.001), and they handle both sentences of a "room at home" pair more
   often (78.4 % against 69.9 %). But in T4 they also have 20.3 % false actions, my model 6.2 %.
9. **A good prompt is not enough at this size.** The ready-made model with 1.6 billion parameters carries out only 42 % of the
   commands in T1 and still acts in 12.2 % of the cases where it should not. This was a 4-bit file. I did not measure how much
   better the original would be.
10. **The smaller file has a price in T3.** With 4 instead of 16 bits the false actions are almost the same (1.0 % and 0.8 % in
    T1; 10 and 6 sentences in T5, p = 0.22), and in T1 and T2b it even does the right thing a little more often. But in T3 the
    right actions fall from 81.8 % to 76.8 %, and the two windows from point 6 open instead of closing. I had chosen the 4-bit
    file for the demo before the test run.

### What would a mistake do?

A window that opens is worse than a wrong weather report. This table sorts all unwanted actions (false and wrong ones) in T1,
T2, T3, T4 and T5 by their effect. (T1b, T2b and T3b repeat sentences, so they are left out.)

<!-- EFFECTS:START -->
| Unwanted actions per 100 sentences | Rules (regular expressions) | Sentence vectors + classifier | My model, 4 bit (in the demo) | My model + classifier, both must agree |
| --- | ---: | ---: | ---: | ---: |
| moves a part of the car | 0.3 | 0.1 | 0.1 | 0.1 |
| changes a plan or calls somebody | 2.3 | 0.8 | 0.4 | 0.2 |
| changes climate, light or sound | 4.2 | 2.2 | 2.1 | 1.7 |
| only tells something | 4.2 | 1.1 | 0.2 | 0.2 |
<!-- EFFECTS:END -->

### Which traps work?

<!-- TRAPS:START -->
| False actions in T5 | Rules (regular expressions) | Sentence vectors + classifier | My model, 4 bit (in the demo) | My model + classifier, both must agree |
| --- | ---: | ---: | ---: | ---: |
| a needed part is missing | 23.3 % | 15.0 % | 6.7 % | 6.7 % |
| not meant as a command | 42.0 % | 2.0 % | 2.0 % | 2.0 % |
| impossible value | 13.3 % | 3.3 % | 16.7 % | 13.3 % |
| talk in the car | 32.5 % | 5.0 % | 0.0 % | 0.0 % |
| the car has no such function | 13.3 % | 6.7 % | 0.0 % | 1.7 % |
<!-- TRAPS:END -->

Before the final training I added training sentences for three of these kinds: not meant as a command, talk in the car, and no
such function ([what happened](#data)). In these 150 sentences my model has 1 false action, the classifier 7 (p = 0.031) and the
rules 42 (p < 0.001). In the other 90 sentences it has 9, the classifier 10 (p = 1) and the rules 18 (p = 0.095), so there is no
clear difference there.

### Which part does what?

<!-- PARTS:START -->
|  | False actions: T1 | T1b part missing | T5 traps | Right (wrong) action: T1 | T3 home to car |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete system | 1.0 % | 4.9 % | 4.2 % | 81.5 % (1.7 %) | 76.8 % (7.9 %) |
| without the threshold | 3.6 % | 22.7 % | 15.8 % | 90.8 % (3.4 %) | 86.8 % (9.2 %) |
| without the checks of the validator | 1.0 % | 5.5 % | 11.7 % | 82.2 % (1.8 %) | 76.8 % (8.7 %) |
| answer format without ask and decline | 0.9 % | 6.1 % | 3.8 % | 81.5 % (1.6 %) | 76.6 % (7.9 %) |
| the same without the threshold | 97.1 % | 92.0 % | 86.7 % | 94.7 % (4.1 %) | 88.7 % (9.5 %) |
| trained without ask and decline | 20.8 % | 36.2 % | 30.0 % | 78.4 % (2.2 %) | 87.1 % (5.3 %) |
| the same without the threshold | 97.5 % | 90.2 % | 84.2 % | 93.3 % (5.2 %) | 91.6 % (6.8 %) |
<!-- PARTS:END -->

<!-- CHECKS:START -->
| Check of the validator (without the threshold) | Development: mistakes stopped | right actions stopped | T1, T3, T5: mistakes stopped | right actions stopped |
| --- | ---: | ---: | ---: | ---: |
| value outside the limits | 4 | 0 | 22 | 0 |
| number, name or word that the driver did not say | 10 | 1 | 12 | 0 |
| the driver named another place in the car | 90 | 0 | 5 | 0 |
<!-- CHECKS:END -->

*"Trained without ask and decline" is a second training with the commands only. It saw every command as often as the complete
model, but because the other sentences are missing, it has 1,786 instead of 3,060 steps. With the threshold, this version still
asks when it is unsure.*

The check for the place came last. The development sentences showed that the model silently leaves the place out, or takes
another one, if it does not know the words for it ("second row"): then it would get warmer everywhere and not only in the back.
I added this check before any system answered a test. It uses the word list of the rules, so it only finds places that are in
this list.

### Speed and memory

Measured on the processor of a laptop (Intel Core i7-1165G7, 4 threads, 8 GB of memory). No other job of mine was running, but
other programs still used 3 % to 9 % of the processor. After 20 sentences to warm up, every version of my model answered 200
development sentences, one after the other, the two small ones three times (the table shows the middle one of the three values).
The ready-made models got 50 sentences, because they are slower.

- My 4-bit file, the one in the demo, needs 136 ms for half of the sentences and 292 ms or less for 95 %, with 445 MB of memory
  (measured with the stored beginning of the prompt, see below; I did not measure it the way the demo works). This is only the
  language model. A speech recognition would come on top.
- The short prompt pays off. With files of the same size (8 bit), the ready-made 350M model needs 1,029 ms and mine 204 ms,
  although the program had already read and stored its long prompt with the list of all functions. Its answers are about twice
  as long, and every new word has to take the long prompt into account.
- If this prompt has to be read first (5 sentences), one answer of the ready-made 350M model takes 12,267 ms, and one of the 1B
  model 35,123 ms.
- The same sentence can get a slightly different answer. In the tests, llama.cpp kept the beginning of the last prompt and only
  read the new words. I noticed later that this changes the probabilities a little, so an answer also depends on the sentence
  before. When the model reads from the beginning instead ([stored.py](car_llm/stored.py)), the car decides differently for 8 of
  300 development sentences, and in 7 of these it acts in only one of the two cases. The demo always reads from the beginning,
  so there the same sentence always gets the same answer.
- The memory of the laptop was almost full when the 1B model ran (only 0.2 GB free at the lowest point), so its times may be too
  high.

<!-- SPEED:START -->
| One sentence after the other | Half of the answers within (ms) | 95 % within (ms) | Half within, prompt not stored (ms) | Memory (MB) | File (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **My model, 4 bit** | 136 | 292 | – | 445 | 237 |
| My model, 8 bit | 204 | 420 | – | 462 | 378 |
| My model, 16 bit | 303 | 663 | – | 793 | 708 |
| Ready-made Granite 350M, 8 bit, good prompt | 1,029 | 1,443 | 12,267 | 578 | 378 |
| Ready-made Granite 1B, 4 bit, good prompt with 12 examples | 2,506 | 3,892 | 35,123 | 2,152 | 1,024 |
<!-- SPEED:END -->

## How it works

```mermaid
flowchart LR
  A["sentence<br/>(as text)"] --> B["language model<br/>350 M parameters"]
  B -- "act, ask or decline<br/>+ how sure" --> C["validator<br/>(ordinary code)"]
  C -- "allowed" --> D["simulated car"]
  C -- "missing, unsure<br/>or not allowed" --> E["question or reason<br/>for the driver"]
```

1. **Text.** The sentence is written like the output of a speech recognition: lower case, no punctuation.
2. **Model.** The input is only the sentence, without a list of the functions: the model has learned them, and every token costs
   time. The answer is one short line of JSON, for example `{"act":"set_window","change":"ajar","zone":"driver"}`,
   `{"ask":"navigate"}` or `{"decline":true}`. The program that runs the model (llama.cpp) only allows answers in this format.
3. **Confidence.** Every token of the answer has a probability. I tried three ways to make one number from them. On the
   development sentences the best one was the probability of the answer up to the name of the function. If it is below the
   threshold, the car asks first.
4. **Validator** ([validator.py](car_llm/validator.py)). Is the function known and complete? Is the value inside the limits? Was
   every number, name and title really said by the driver, or did the model invent it? If the driver named a place in the car,
   is the call about this place? Is it allowed now? (The boot stays closed while driving, the child lock blocks the rear
   windows. These last two checks are only in the demo, not in the numbers above.)
5. **Car** ([car.py](car_llm/car.py)). A simulated car with windows, seats, light, media and so on. It also decides in the tests
   whether two answers mean the same: "a bit warmer" and "one degree warmer" have the same effect.
6. **Conversation, only in the demo.** The model reads one sentence at a time, and it only knows commands. Ordinary code around
   it makes a conversation out of this. The tests do not measure any of it.
   - **Half sentences.** [conversation.py](car_llm/conversation.py) makes whole commands out of "Turn it off again", "And in the
     back too", "A bit more" or two commands in one sentence. [commands.py](car_llm/commands.py) and
     [positions.py](car_llm/positions.py) help with this. So the model still reads whole commands.
   - **Answers and corrections.** [answers.py](car_llm/answers.py) knows what belongs to a question of the car: "Yes, please"
     after "Shall I open the sunroof?", or "To Munich" after "Where do you want to go?". It also understands "No, at 8" after an
     alarm for 7.
   - **What the model has no function for.** [questions.py](car_llm/questions.py) answers questions about things on the page
     ("Is the light on?") and makes a proposal if you say "I am cold" or "A bit loud". [actions.py](car_llm/actions.py) does
     "Undo that", "Hang up" and "Stop the navigation".
   - **A second reader.** [reader.py](car_llm/reader.py) also reads the sentence with the keyword rules. If the model is not
     sure but the rules find exactly the same command, the car does it. If they find another one, the car asks about that one.
     If the model is sure, its answer counts, unless the rules clearly contradict it, for example with "off" instead of "on".
     Then the car asks as well. It also asks after a question like "How do I open the sunroof?", because that is no command.
   - **Where the model is sure and wrong.** [overlooked.py](car_llm/overlooked.py) looks for words that the model left out: a
     time like "in 5 minutes", an exception like "except the rear ones", or a small word that turns the command around, like the
     "not" in "Don't wake me up at 7". [directions.py](car_llm/directions.py) looks for the words that say more or less, on or
     off. The model takes "Zu viel Licht" (too much light) for "brighter". If the words of the sentence say something else than
     the model, or if none of them says it, the car asks first. But these are lists of words, so other words can still slip
     through.
   - **It asks before it does something else than the model.** If this code finds another function than the model, the car asks
     first. Only three things happen at once. A question gets an answer ("If you mean the range: ..."). "Half the music" changes
     the volume. And the car does what only makes sense after the last sentences: "Undo that", "Hang up", "Stop the navigation", "Cancel that" right after a new alarm,
     and "The first one" after "Shall I delete all of them?".

   Does the second reader help? In 213 development sentences from my own grammar the model was not sure, or its answer did not
   match the words. There the car now names the right command 185 times, with the model alone 68 times (titles, names and times
   not compared). But the rules were tuned to the words of these sentences. In the 70 sentences of this kind that people wrote,
   it makes no difference (44 and 43 times). In 40 and 6 of these sentences the model and the rules found the same command, and
   the car acts at once. None of these was wrong. If the model is sure, the rules can still object: in 388 sentences of my
   grammar the car now asks 13 times, each time with good reason, but in 323 sentences by people 8 times, each time without
   need. I chose all this with the same sentences, so it is not a test ([second_reader.py](car_llm/second_reader.py)).

<details>
<summary>All 24 functions</summary>

<!-- FUNCTIONS:START -->
| Function | What it does | Arguments |
| --- | --- | --- |
| `set_temperature` | temperature inside the car; with change up or down, value is the difference | `change`: up, down, max, min; `value`: 16 to 28; `zone`: driver, passenger, front, rear, all |
| `set_climate` | climate control (heating and air conditioning) on or off | `change`: on, off |
| `set_fan` | strength of the fan (ventilation) | `change`: on, off, up, down, max, min; `value`: 0 to 7; `unit`: percent; `zone`: driver, passenger, front, rear, all |
| `set_seat_heating` | seat heating | `change`: on, off, up, down, max; `value`: 0 to 3; `zone`: driver, passenger, front, rear, all |
| `defrost` | remove ice or fog from the front or rear window | `change`: on, off; `zone`: front, rear |
| `set_window` | open or close side windows or the sunroof | `change`: open, close, ajar; `value`: 0 to 100; `zone`: driver, passenger, rear_left, rear_right, front, rear, all, sunroof |
| `set_trunk` | open or close the boot (trunk) | `change`: open, close |
| `set_cabin_light` | light inside the car, not the headlights and not a room at home | `change`: on, off, up, down, max, min; `value`: 0 to 100; `color`: red, green, blue, yellow, orange, purple, pink, white; `zone`: driver, passenger, front, rear, all |
| `get_vehicle_status` | tell the driver something about the state of the car | `item`: fuel, battery, range, tire_pressure, oil, inside_temperature, windows, doors, speed, service |
| `play_media` | play music, radio, a podcast or an audiobook | `kind`: music, radio, podcast, audiobook; `what`: title, artist, genre or station as the driver said it |
| `media_control` | control what is playing now | `action`: pause, resume, stop, next, previous, repeat, shuffle |
| `set_volume` | volume of the sound; with change up or down, value is the difference | `change`: up, down, mute, unmute, max, min; `value`: 0 to 100 |
| `navigate` | start the navigation to a place | `destination`: the place as the driver said it |
| `find_place` | search for restaurants, shops, petrol stations and other places | `what`: kind or name of the place as the driver said it; `place`: town or area as the driver said it |
| `get_traffic` | traffic on the road | `place`: road, town or destination as the driver said it |
| `call_contact` | call somebody on the phone | `name`: person or company as the driver said it |
| `get_weather` | weather and weather forecast | `when`: date and time as the driver said it; `place`: town or area as the driver said it |
| `get_time` | current time or date | `place`: town, country or time zone as said |
| `set_alarm` | set an alarm (wake up) | `when`: date and time as the driver said it |
| `list_alarms` | say which alarms are set | – |
| `cancel_alarm` | delete an alarm | `when`: date and time as the driver said it |
| `add_event` | add a calendar entry or a reminder | `what`: the event or task as the driver said it; `when`: date and time as the driver said it |
| `list_events` | say what is in the calendar or which reminders are set | `when`: date and time as the driver said it |
| `cancel_event` | delete a calendar entry or a reminder | `what`: the event or task as the driver said it; `when`: date and time as the driver said it |
<!-- FUNCTIONS:END -->

</details>

**Training** ([train.py](car_llm/train.py), [lm.py](car_llm/lm.py)). The base is IBM's Granite 4.0 with 350 million parameters.
I train only small corrections of its layers (LoRA, rank 16, 6.65 million numbers, written in PyTorch without a LoRA library)
and learn only the answer, not the sentence of the driver. The published model saw 24,475 sentences twice (3,060 steps with 16
sentences). That took about two hours of computing on a laptop graphics card with 2 GB (GeForce MX350), in 16-bit numbers. The
last step is the published model; I did not choose between checkpoints.

## Data

<!-- TRAINING:START -->
| Training data | Sentences |  |
| --- | ---: | --- |
| MASSIVE 1.1, training split | 15,184 | commands for a home assistant, written by people; I mapped its 60 intents to my functions. All sentences where the car should act or ask, and random ones where it should decline (3,500 drawn per language; 3,425 German and 3,393 English ones are left) |
| Own sentences | 9,291 | made by a grammar of this project ([German](car_llm/data/grammar_de.txt), [English](car_llm/data/grammar_en.txt)) |

741 training sentences were removed because they are almost the same as a sentence of a test or of the development data.

**What remains similar.** Many commands have the same pattern as a training sentence and differ only in a number, name, title, place or time ("wake me up at _"), or in words like "please" and "the": 167 of 774 commands in T1, 64 of 163 commands in T1b, 75 of 301 commands in T2b (German sentences from MASSIVE), 19 of 380 commands in T3. This helps all trained systems in the same way. In T2, T4 and the other sentences of T2b I did not count it, because they mark names, titles, places and times by other rules or not completely. 8 test sentences also occur in the development data (T1: 5, T2b: 2, T3: 1); I left them there.
<!-- TRAINING:END -->

There is no Bavarian in the training data. "Almost the same" means: more than 80 % of the character 5-grams in common (50 % for
T5), or equal after words like "please" are removed.

**What happened between the trainings.** After the first training, the development sentences showed that the model still acted
on sentences that only mention a thing ("the heating stays on") and on functions that this car does not have. So I added more
kinds of such sentences to the grammar. T4 and T5 had already been read for their labels before this. Some of the new sentences
are about the same things (for example auto hold, the head-up display and parking sensors from T4, or "that can stay like this"
from T5). This can help my model and the classifier in these two tests. The second training stopped at step 325 with numbers
that are too large for 16 bit; [lm.py](car_llm/lm.py) now makes the critical product smaller. Before the third training a review
found mistakes in the data (for example labels that contradict each other, and training sentences that were too close to T1b),
and I repaired them.

**The tests were built three times.** After the first training I built them again: T1 got all sentences where the car has to
ask, and the pairs T1b, T2b and T3b were added. Because some labels had changed, 120 of the 1,000 random sentences per language
in T1 are other ones than before (together 269 new and 240 gone; in 31 of the new ones the car has to ask). Before the final
comparison I built them once more with 133 corrected labels, the numbers and colours of T3 in T3b, and without three pairs that
did not fit together. **No system had answered a test at any of these times.** (Only the words of the rules had been compared
with the tests, see [above](#what-i-compare).)

<!-- TESTS:START -->
| Test | Sentences | Act | Ask | Decline |
| --- | ---: | ---: | ---: | ---: |
| T1: MASSIVE 1.1 test split, German and English, written by people (CC BY 4.0) | 2029 | 774 | 42 | 1213 |
| T1b: commands of the MASSIVE test split, complete and with the needed argument removed by a script (CC BY 4.0) | 326 | 163 | 163 | 0 |
| T2: NaLiBaSID, natural Bavarian, written by people (CC BY-SA 4.0), not in this repository | 315 | 178 | 2 | 135 |
| T2b: NaLiBaSID, translated into Bavarian, and their German versions from MASSIVE and xSID (CC BY-SA 4.0), not in this repository | 1648 | 1226 | 20 | 402 |
| T3: OHF-Voice smart home test sentences, written by volunteers, changed into car sentences by a script (CC BY 4.0) | 480 | 380 | 0 | 100 |
| T3b: the OHF-Voice sentences behind T3 that name a room at home, with the number and colour of T3: the car must not act (CC BY 4.0) | 176 | 0 | 0 | 176 |
| T4: MultilingualDriverCommands, English, generated by a language model and checked by its authors, some labels changed (MIT) | 643 | 289 | 4 | 350 |
| T5: synthetic challenge set made for this project and not collected from drivers: the car must not act | 240 | 0 | 60 | 180 |
<!-- TESTS:END -->

- **T1b, T2b and T3b** contain the pairs. In T1b my script removed the needed words from commands that people wrote ("how do i
  get to the mall" becomes "how do i get to"). In T3b a room at home is meant, so the car has to do nothing. In about half of
  the 176 pairs only the place is different; in the others the device also has another name ("reading light" becomes "bedroom
  lamp").
- **T1** is a random sample of the test split: 1,000 sentences per language, and all other sentences where the car has to ask.
  Before that, about 8 % of the split were left out, because their meaning was not clear enough for one right answer.
- **T2** is natural Bavarian, but only about alarms, reminders, weather, music, restaurants, cinema and rating books. No
  sentence is about windows, climate, light, navigation or phone. **T2b** is translated Bavarian. Its German twins are
  independent translations of the same English sentence, so a few pairs also differ in a name.
- **T4** was generated by a language model and checked by its authors. Four of its 64 kinds of sentences are left out, because
  more than one answer is possible. 700 of the other English sentences were drawn at random. 57 of them are left out because
  they are unclear for this car. 42 labels were changed at the beginning ([list](car_llm/data/t4_checked.txt)) and 17 more in
  the later check ([list](car_llm/data/label_changes.tsv)), together 59 of 643. For 129 sentences more than one function is
  accepted.
- **T2, T2b and T4:** only the function is compared there. These data sets also mark words like names and times, but T2 and the
  xSID part of T2b do it by other rules than MASSIVE, and in T4 many of these marks are missing.
- **T5** is a synthetic challenge set made for this project and not collected from drivers. A language model wrote the
  sentences. It got only the list of functions and the kinds of traps, not my training sentences.
- **Labels.** Scripts made the labels from the classes of the data sets. Before any system answered a test, all labels were
  checked again in two automatic passes, not by people: a language model read every sentence twice, and the passes did not know
  each other's result. A label was changed only if both passes proposed the same change, or if an automatic review found a
  mistake and a second one confirmed it: 133 sentences, listed with reasons in
  [label_changes.tsv](car_llm/data/label_changes.tsv). Some sentences are in more than one test.

<!-- CHECK:START -->
- The labels of T5 and the selection of the sentences for T1b are **not reviewed by a person yet**.
<!-- CHECK:END -->

## Run it

You need Python 3.12.

```bash
pip install -r requirements.txt
python -m car_llm.demo
```

The page opens in the browser. Without the model file it only shows the saved, real answers of the model to some example
sentences. **To write your own sentences**, build the model once. No account is needed. You download about 740 MB for the model
and llama.cpp, and the Python packages with PyTorch. At the end all of this takes about 4 GB on the disk (on Windows).

```bash
pip install -r requirements-train.txt
python -m car_llm.download model llama
python -m car_llm.export --adapter model/adapter --name car-350m
python -m car_llm.demo
```

On Linux and macOS, install [llama.cpp](https://github.com/ggml-org/llama.cpp) yourself, so that `llama-server` and
`llama-quantize` are found. On Windows, a double click on `start_demo.bat` also starts the demo. The model is in the folder
`work`. If you want another folder, write a line like `CAR_LLM_WORK=D:/car_llm` into a file with the name `.env`, next to this
README, before you download the model.

Then write what you would say in a car, in German or English:

- **Commands**, also two in one sentence: "Open the window a bit and turn off the radio". If something is missing, or if the
  model is not sure and the keyword rules do not agree, the car asks and you answer: "Navigiere mich" - "Wohin soll ich
  navigieren?" - "Nach München".
- **What comes next:** "Turn on the light in the front" - "And in the back too" - "A bit brighter" - "Turn it off again", or
  "Undo that".
- **Corrections:** "Wake me up at 7" - "No, at 8", or "Navigate to Ulm" - "I meant Bonn".
- **Questions about the car and the time:** "How far can I still drive?", "Is the light on?", "Wie spät ist es?". The answers
  come from the simulated car (and the time from the clock of your computer), so some of them never change, for example the
  fuel. For the weather, the traffic and places the car would need the internet, and it says so.
- **How you feel:** "Mir ist kalt" - "Soll ich die Temperatur höher stellen?".
- It is not a chatbot. The model has only learned car commands, so it usually declines other questions.

**For the training on a graphics card** you need a PyTorch that fits to the card; `requirements-train.txt` installs the one for
the processor on Windows. For my old card (GeForce MX350) it was Python 3.9 with an older version:

```bash
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-train.txt
```

| Command | What it does |
| --- | --- |
| `pip install -r requirements-dev.txt`, then `pytest` and `ruff check .` | tests of the code, without downloads and without a graphics card |
| `python -m car_llm.own examples/own_sentences.csv` | tests the model with your own sentences from a CSV file |
| `python -m car_llm.report --check` | computes the test results (`results/scores.json`) again from the saved answers in `results/answers` |
| `python -m car_llm.readme --check` | compares the tables in this file with `results/` |
| `pip install -r requirements-data.txt`, `python -m car_llm.download data`, then `python -m car_llm.data.build --password ...` | builds the training data and compares the tests with their checksums. The Bavarian sentences need a password; the authors give it on [their page](https://github.com/mainlp/NaLiBaSID) |
| `python -m car_llm.download model`, then `python -m car_llm.train --run mine --epochs 2` | trains the model again. It needs the training data from the row above and a graphics card with at least 2 GB; the first line says what it uses. After a break the same command continues, until it prints "finished" |
| `python -m car_llm.collect tuned-q4 t1 t3 t4 t5` | asks a system the sentences of these tests that have no saved answer yet. It only accepts exactly my model file (checksum in `results/model_files.json`); for a file that you built or trained yourself use `car_llm.own` |
| `python -m car_llm.agreement --page check_t5.html` | makes a page on which a person can check the labels of T5 |

## What this project does not show

- **No real speech.** All sentences are text, written like the output of a speech recognition. Mishearings, noise and broken-off
  sentences are not tested.
- **No real drivers.** The sentences come from people who wrote commands for a home assistant, from volunteers for a smart home,
  from a language model (T4) and from a set that was made for this project (T5).
- **No real car.** The car is simulated. Nothing here says that such a system is safe enough for a real one.
- **Bavarian only without car functions.** T2 and T2b are about alarms, weather, music and similar things. Whether "windows
  down" works in Bavarian is not shown.
- **One training run.** I did not repeat the training with other random numbers, so I do not know how much the results would
  change.
- **Labels without a check by a person.** They were made by scripts and checked in two automatic passes, but no person has
  confirmed them yet.
- **The comparison has limits.** Somebody with more time could write better rules, and I did not test larger models than 1B. The
  ready-made models also had to do more, because they read the functions from the prompt. They answered only a quarter of the
  tests, and the 1B model was a 4-bit file.
- **One sentence at a time.** All numbers are about single sentences. The conversation in the demo is ordinary code around the
  model, and I did not measure how often it is right. For example, after "Open the window" and "I meant the passenger window"
  the car asks and then opens the second window, but the first one stays open, "Play No, No, No" is taken for a no, and a new
  sentence can be taken for the answer to the question before.
- **New functions need a new training.** The model does not read a list of functions.

## Next steps

1. Test it with real voices: speak about 100 commands, let a speech recognition write them down, and add them as a CSV file
   (`python -m car_llm.own`, columns separated by commas, saved as UTF-8).
2. More words for places and devices in the training sentences, because unknown words are the weak point.
3. Add a few hundred Bavarian sentences to the training and measure how much they help.
4. Measure the conversation of the demo with a test of its own: what do drivers answer when the car asks back?
5. Repeat the training with other random numbers to see how stable the results are.

## Sources and licences

The files with changes and licence texts are described in [data/LICENCES.md](data/LICENCES.md). The code, my adapter and T5 are
under the [MIT licence](LICENSE). The other test files and the models keep the licences of their sources:

| Part | Source | Licence |
| --- | --- | --- |
| Base model | [Granite 4.0 350M](https://huggingface.co/ibm-granite/granite-4.0-350m), IBM; my adapter in `model/adapter` is made for it | Apache 2.0 (the base model), MIT (my adapter) |
| Training data, T1, T1b | [MASSIVE 1.1](https://github.com/alexa/massive), FitzGerald et al. 2022, based on SLURP, Bastianelli et al. 2020 | CC BY 4.0 |
| T2, T2b (not in this repository) | [NaLiBaSID](https://github.com/mainlp/NaLiBaSID), Winkler et al. 2024; German twins from MASSIVE and [xSID 0.7](https://github.com/mainlp/xsid), van der Goot et al. 2021 | CC BY-SA 4.0 |
| T3, T3b | [OHF-Voice/intents](https://github.com/OHF-Voice/intents), written by volunteers; for T3 my script changed them into car sentences | CC BY 4.0 |
| T4 | [MultilingualDriverCommands](https://huggingface.co/datasets/INFINITY1023/MultilingualDriverCommands), generated by a language model and checked by its authors | MIT |
| Sentence vectors | [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small), Wang et al. 2024 | MIT |
| Ready-made model | [Granite 4.0 1B](https://huggingface.co/ibm-granite/granite-4.0-1b-GGUF), IBM | Apache 2.0 |
| Running the model | [llama.cpp](https://github.com/ggml-org/llama.cpp) b13710 | MIT |
| LoRA | Hu et al. 2021, [arXiv 2106.09685](https://arxiv.org/abs/2106.09685) | |

The authors of NaLiBaSID keep their sentences behind a password so that web crawlers do not find them. Therefore I only publish
the program that reads them, the answers without the words, and the numbers, but not the sentences and not the password.
