# Experiment report: how prompting changes a language model's answers

**Aaditya Bairagi**, B.Tech CSE (AI/ML), Sushila Devi Bansal College of Engineering, Indore. Prepared during an internship as AI Engineer Intern (Generative AI) at Voidmain Technologies.

**Supplying the right context was the only technique that gave correct answers to a question the model could not know.** Few-shot and structured prompts controlled the format well, but they did not add knowledge: the model filled the requested format with invented facts.

## Setup

| | |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, on a laptop CPU |
| Date | 18 December 2026 |
| Settings | Temperature 0.7, top-p 1, maximum 224 output tokens |
| Repeats | 3 per technique, seeds 11, 12 and 13 |
| Raw data | `data/samples/demo_experiments.json` and `sample_experiments.csv` |

Two questions were used.

- **Private question:** "How many books can a student borrow from the Greenfield College library, and what is the late fine?" The library is fictional. The answer (6 books, 3 rupees per day for each book) exists only in the note given to the contextual prompt.
- **General question:** "Explain what a context window is in a large language model and why it matters."

Scores are automatic word and layout checks, not human judgement. *Accuracy* is the share of reference facts found in the answer. *Completeness* is the share of required topics mentioned.

## Experiments 1 to 4: four prompting techniques

**Private question**

| Technique | Accuracy | Completeness | Relevance | Format consistency | Input tokens | Output tokens | Latency |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0% | 100% | 89% | 100% | 45 | 28 | 1.9 s |
| Few-shot | 0% | 100% | 33% | 100% | 129 | 21 | 1.6 s |
| Contextual | **100%** | 100% | 59% | 100% | 148 | 34 | 2.3 s |
| Structured | 0% | 100% | 81% | 100% | 103 | 90 | 5.6 s |

**General question**

| Technique | Accuracy | Completeness | Relevance | Format consistency | Input tokens | Output tokens | Latency |
|---|---|---|---|---|---|---|---|
| Zero-shot | 0% | 33% | 83% | 33% | 41 | 126 | 7.6 s |
| Few-shot | 50% | 56% | 56% | 100% | 159 | 49 | 3.3 s |
| Contextual | **100%** | 100% | 72% | 100% | 126 | 55 | 3.5 s |
| Structured | 0% | 33% | 83% | 100% | 99 | 104 | 6.4 s |

### Observations

1. **Zero-shot:** the model never said it did not know the library's rules. It answered 3, 5 and 3 books, with fines of "$1", "$10 for each day" and "10 checkouts". On the general question its layout changed between runs.
2. **Few-shot:** on the general question all three answers copied the two-line format of the examples and were less than half as long as the zero-shot answers. On the private question two of three copied the pattern, with invented limits of 10 and 5 books.
3. **Contextual:** every answer contained the right limit and fine. One also added "for a total of up to 12 books", which is not in the note.
4. **Structured:** all 6 replies were valid JSON with the right fields on the first try. None contained the reference facts. A valid format says nothing about truth.
5. **Cost:** extra instructions raise input tokens, but on this computer latency mostly followed the number of *output* tokens.

## Experiment 5: temperature

Prompt: "Write a one-sentence slogan for a small coffee shop near a university." Five answers per setting.

| Temperature | Different answers | Average word overlap | What the text looked like |
|---|---|---|---|
| 0 | 1 of 5 | 100% | The same sentence every time |
| 0.7 | 5 of 5 | 14% | Varied, readable slogans |
| 1.5 | 5 of 5 | 0.4% | Mostly broken text, mixed languages and code fragments |

Raising the temperature increased variety, then destroyed meaning. At 1.5 with top-p 1, very unlikely tokens are chosen often enough to derail a sentence. Larger models usually tolerate higher temperatures better.

## Experiment 6: tokens and the context window

The same question was asked with the library note repeated to make the prompt longer.

| Copies of the note | Input tokens | Share of the 32,768-token window | Latency for about 34 output tokens |
|---|---|---|---|
| 1 | 148 | 0.5% | 2.1 s |
| 5 | 440 | 1.3% | 3.0 s |
| 10 | 805 | 2.5% | 3.8 s |
| 25 | 1,900 | 5.8% | not run |
| 50 | 3,725 | 11.4% | not run |

About 650 extra input tokens added 1.7 seconds. The answer stayed correct at all three sizes that were run.

## Limitations

- **The scores can be fooled.** The "12 books" answer scored 100% because the check looks for expected facts, not for added errors. Completeness was 100% for wrong answers too, because they mentioned books and a fine. One contextual answer to the general question said the model "can no longer see new text", which is backwards, and still scored 100%.
- **Relevance measures shared words.** Few-shot scored lowest on the private question mainly because its short format does not repeat the question.
- **The contextual comparison is not equal.** That prompt contained the answer and the others did not. This is the point of the technique, but it means the result is not evidence that contextual prompts are better when no useful context exists.
- **The test is small:** one small model, two questions and three repeats. The percentages describe these runs only.
- **Latency** depends on the computer and what else it is running.

- **Valid JSON is not guaranteed.** The 6 of 6 result holds for these two questions. In a separate check at temperature 0.2 on three other tasks, 3 of 6 replies failed validation. In one failure that was inspected, the model wrote nested objects where the schema asks for plain text.

## Conclusions

- Use **zero-shot** for simple tasks the model already knows, and check the facts.
- Use **few-shot** to fix the style or layout of the answer.
- Use **contextual** prompting whenever the answer depends on private, recent or specific information.
- Use **structured** prompting when a program will read the answer, and validate every reply.
- The techniques solve different problems and can be combined, for example context for the facts and a JSON schema for the format.
